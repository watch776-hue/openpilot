import math
import numpy as np
from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, make_tester_present_msg, structs
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.volkswagen import mebcan, mlbcan, mqbcan, pqcan
from opendbc.car.volkswagen.values import CanBus, CarControllerParams, VolkswagenFlags, VolkswagenSafetyFlags

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState

HCA_MAX_ABS_ANGLE_FULL_DEG = 85.0
HCA_HYSTERESIS_REENTRY_ANGLE_DEG = 95.0
HCA_MAX_ABS_ANGLE_STANDBY_DEG = 105.0
HCA_MAX_ABS_RATE_FULL_DEG_S = 140.0
HCA_MAX_ABS_RATE_STANDBY_DEG_S = 190.0
HCA_DRIVER_PRESSED_ANGLE_FULL_DEG = 65.0
HCA_DRIVER_PRESSED_RATE_FULL_DEG_S = 110.0
HCA_DRIVER_PRESSED_SCALE = 0.75

RADAR_UDS_TX_ADDR = 0x757
TESTER_PRESENT_STEP = 50  # 2Hz at 100Hz CarController loop
GRA_MIN_TARGET_KPH = 30


def compute_hca_envelope_scale(
  steering_angle_deg: float,
  steering_rate_deg: float,
  driver_pressed: bool = False,
) -> tuple[float, bool]:
  abs_angle = abs(float(steering_angle_deg))
  abs_rate = abs(float(steering_rate_deg))

  if not math.isfinite(abs_angle) or not math.isfinite(abs_rate):
    return 0.0, False

  if abs_angle >= HCA_MAX_ABS_ANGLE_STANDBY_DEG or abs_rate >= HCA_MAX_ABS_RATE_STANDBY_DEG_S:
    return 0.0, False

  if driver_pressed:
    angle_span = HCA_MAX_ABS_ANGLE_STANDBY_DEG - HCA_DRIVER_PRESSED_ANGLE_FULL_DEG
    rate_span = HCA_MAX_ABS_RATE_STANDBY_DEG_S - HCA_DRIVER_PRESSED_RATE_FULL_DEG_S
    angle_scale = (
      1.0 if abs_angle <= HCA_DRIVER_PRESSED_ANGLE_FULL_DEG
      else (HCA_MAX_ABS_ANGLE_STANDBY_DEG - abs_angle) / angle_span
    )
    rate_scale = (
      1.0 if abs_rate <= HCA_DRIVER_PRESSED_RATE_FULL_DEG_S
      else (HCA_MAX_ABS_RATE_STANDBY_DEG_S - abs_rate) / rate_span
    )
    scale = HCA_DRIVER_PRESSED_SCALE * min(angle_scale, rate_scale)
  else:
    angle_span = HCA_MAX_ABS_ANGLE_STANDBY_DEG - HCA_MAX_ABS_ANGLE_FULL_DEG
    rate_span = HCA_MAX_ABS_RATE_STANDBY_DEG_S - HCA_MAX_ABS_RATE_FULL_DEG_S
    angle_scale = (
      1.0 if abs_angle <= HCA_MAX_ABS_ANGLE_FULL_DEG
      else (HCA_MAX_ABS_ANGLE_STANDBY_DEG - abs_angle) / angle_span
    )
    rate_scale = (
      1.0 if abs_rate <= HCA_MAX_ABS_RATE_FULL_DEG_S
      else (HCA_MAX_ABS_RATE_STANDBY_DEG_S - abs_rate) / rate_span
    )
    scale = min(angle_scale, rate_scale)

  return float(np.clip(scale, 0.0, 1.0)), True


class HCAMitigation:
  """
  Manages HCA fault mitigations for VW/Audi EPS racks:
    * Reduces torque by 1 (inward toward zero) for a single frame after commanding the same torque value for too long
  """

  def __init__(self, CCP):
    self._max_same_torque_frames = CCP.STEER_TIME_STUCK_TORQUE / (DT_CTRL * CCP.STEER_STEP)
    self._same_torque_frames = 0

  def update(self, apply_torque, apply_torque_last):
    if apply_torque != 0 and apply_torque_last == apply_torque:
      self._same_torque_frames += 1
      if self._same_torque_frames > self._max_same_torque_frames:
        apply_torque -= (1, -1)[apply_torque < 0]
        self._same_torque_frames = 0
    else:
      self._same_torque_frames = 0

    return apply_torque


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.CCP = CarControllerParams(CP)
    self.CAN = CanBus(CP)
    self.packer_pt = CANPacker(dbc_names[Bus.pt])
    self.aeb_available = not CP.flags & VolkswagenFlags.PQ

    if CP.flags & VolkswagenFlags.MEB:
      self.meb_long_state = mebcan.MebLongStateMachine(self.CP, self.CCP)

    if CP.flags & VolkswagenFlags.PQ:
      self.CCS = pqcan
    elif CP.flags & VolkswagenFlags.MLB:
      self.CCS = mlbcan
    else:
      self.CCS = mqbcan

    self.apply_torque_last = 0
    self.apply_curvature_last = 0.
    self.steering_power_last = 0
    self.accel_last = 0.
    self.lead_distance_bars_last = None
    self.distance_bar_frame = 0
    self.gra_acc_counter_last = None
    self.gra_button_pulse_ticks = 0
    self.gra_button_cooldown_ticks = 0
    self.gra_pulse_action: str | None = None
    self._hca_envelope_standby = False
    self.aeb_spoof_enabled = bool(
      CP.openpilotLongitudinalControl
      and any(cfg.safetyParam & VolkswagenSafetyFlags.AEB_SPOOF for cfg in CP.safetyConfigs)
    )
    self.hca_mitigation = HCAMitigation(self.CCP)

  def update(self, CC, CS, now_nanos):
    actuators = CC.actuators
    hud_control = CC.hudControl
    can_sends = []

    self.CAN = CanBus(self.CP)
    uds_radar_reawakened = bool(getattr(CS, "uds_radar_reawakened", False))
    op_long_allowed = bool(self.CP.openpilotLongitudinalControl and not uds_radar_reawakened)
    is_mqb_platform = not bool(self.CP.flags & (VolkswagenFlags.PQ | VolkswagenFlags.MLB | VolkswagenFlags.MEB))
    mqb_safety_rx_healthy = bool(getattr(CS, "mqb_safety_rx_healthy", True)) if is_mqb_platform else True
    panda_op_controls_allowed = bool(getattr(CS, "panda_op_controls_allowed", True)) if is_mqb_platform else True
    raw_gas_pressed = bool(CS.out.gasPressed or (is_mqb_platform and getattr(CS, "_pcm_gas_pressed", False)))
    mqb_effective_long_active = bool(
      CC.longActive
      and not raw_gas_pressed
      and not CS.out.brakePressed
      and CS.out.cruiseState.available
      and not CS.out.accFaulted
      and CS.out.canValid
      and mqb_safety_rx_healthy
      and panda_op_controls_allowed
    )
    self.aeb_spoof_enabled = bool(
      op_long_allowed
      and any(cfg.safetyParam & VolkswagenSafetyFlags.AEB_SPOOF for cfg in self.CP.safetyConfigs)
    )

    # **** Steering Controls ************************************************ #

    if self.frame % self.CCP.STEER_STEP == 0:
      apply_torque = 0
      if self.CP.flags & VolkswagenFlags.MEB:
        # Logic to avoid HCA refused state:
        #   * steering power as counter and near zero before OP lane assist deactivation
        # MEB rack can be used continuously without time limits
        # maximum real steering angle change ~ 120-130 deg/s

        if CC.latActive:
          hca_enabled = True
          # compensate the gap between measured and current curvature
          apply_curvature = actuators.curvature + (CS.curvature_meas - CC.currentCurvature)
          apply_curvature = self.CCP.CURVATURE_LIMITS.apply_limits(apply_curvature, self.apply_curvature_last, CS.out.vEgoRaw, CS.curvature_meas,
                                                                   CC.latActive, self.CCP.STEER_STEP)

          min_power = max(self.steering_power_last - self.CCP.STEERING_POWER_STEP, self.CCP.STEERING_POWER_MIN)
          max_power = min(self.steering_power_last + self.CCP.STEERING_POWER_STEP, self.CCP.STEERING_POWER_MAX)
          target_power_driver = int(np.interp(abs(CS.out.steeringTorque), [self.CCP.STEER_DRIVER_ALLOWANCE, self.CCP.STEER_DRIVER_MAX],
                                                                          [self.CCP.STEERING_POWER_MAX, self.CCP.STEERING_POWER_MIN]))
          target_power = int(np.interp(CS.out.vEgo, [0., 0.5], [self.CCP.STEERING_POWER_MIN, target_power_driver]))
          steering_power = min(max(target_power, min_power), max_power)

        else:
          if self.steering_power_last > 0:  # keep HCA alive until steering power has reduced to zero
            hca_enabled = True
            apply_curvature = float(np.clip(CS.curvature_meas, -self.CCP.CURVATURE_MAX, self.CCP.CURVATURE_MAX))
            steering_power = max(self.steering_power_last - self.CCP.STEERING_POWER_STEP, 0)
          else:
            hca_enabled = False
            apply_curvature = 0.  # inactive curvature
            steering_power = 0

        can_sends.append(mebcan.create_steering_control(self.packer_pt, self.CAN.pt, apply_curvature, hca_enabled, steering_power))
        self.apply_curvature_last = apply_curvature
        self.steering_power_last = steering_power

      else:
        is_mqb = not bool(self.CP.flags & (VolkswagenFlags.PQ | VolkswagenFlags.MLB))
        safe_driver_torque = float(CS.out.steeringTorque) if math.isfinite(CS.out.steeringTorque) else 0.0
        angle_finite = math.isfinite(CS.out.steeringAngleDeg)
        rate_finite = math.isfinite(CS.out.steeringRateDeg)

        has_alka_flag = any(
          cfg.safetyParam & VolkswagenSafetyFlags.ALWAYS_ON_LATERAL for cfg in self.CP.safetyConfigs
        )
        alka_allowed = bool(
          is_mqb
          and has_alka_flag
          and CS.out.cruiseState.available
          and CS.out.vEgoRaw > 0
          and CS.out.canValid
          and not CS.out.steerFaultPermanent
          and mqb_safety_rx_healthy
          and getattr(CS, "panda_alka_allowed", True)
        )
        op_long_lat_allowed = bool(
          op_long_allowed
          and CC.longActive
          and CS.out.canValid
          and not CS.out.accFaulted
          and mqb_safety_rx_healthy
          and panda_op_controls_allowed
        )
        mqb_controls_lat_allowed = bool(
          CS.out.cruiseState.available
          and (
            op_long_lat_allowed
            or (
              self.CP.pcmCruise
              and getattr(CS, "pcm_controls_allowed", False)
              and CS.out.canValid
              and mqb_safety_rx_healthy
            )
          )
        )
        mqb_lat_allowed = (not is_mqb) or alka_allowed or mqb_controls_lat_allowed

        if CC.latActive and mqb_lat_allowed:
          if is_mqb:
            env_scale, hca_active_allowed = compute_hca_envelope_scale(
              CS.out.steeringAngleDeg, CS.out.steeringRateDeg, CS.out.steeringPressed
            )
            if not hca_active_allowed:
              self._hca_envelope_standby = True
            elif (
              angle_finite
              and rate_finite
              and abs(CS.out.steeringAngleDeg) <= HCA_HYSTERESIS_REENTRY_ANGLE_DEG
              and abs(CS.out.steeringRateDeg) <= HCA_MAX_ABS_RATE_FULL_DEG_S
            ):
              self._hca_envelope_standby = False

            effective_scale = 0.0 if self._hca_envelope_standby else env_scale
          else:
            effective_scale = 1.0

          raw_torque = float(actuators.torque) if math.isfinite(actuators.torque) else 0.0
          raw_torque = float(np.clip(raw_torque, -1.0, 1.0))
          new_torque = int(round(raw_torque * self.CCP.STEER_MAX * effective_scale))
          apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last, safe_driver_torque, self.CCP)
        else:
          if is_mqb:
            if (
              not angle_finite
              or not rate_finite
              or abs(CS.out.steeringAngleDeg) >= HCA_MAX_ABS_ANGLE_STANDBY_DEG
              or abs(CS.out.steeringRateDeg) >= HCA_MAX_ABS_RATE_STANDBY_DEG_S
            ):
              self._hca_envelope_standby = True
            elif (
              abs(CS.out.steeringAngleDeg) <= HCA_HYSTERESIS_REENTRY_ANGLE_DEG
              and abs(CS.out.steeringRateDeg) <= HCA_MAX_ABS_RATE_FULL_DEG_S
            ):
              self._hca_envelope_standby = False
          else:
            self._hca_envelope_standby = False

          if self.apply_torque_last != 0 and mqb_lat_allowed:
            apply_torque = apply_driver_steer_torque_limits(0, self.apply_torque_last, safe_driver_torque, self.CCP)
          else:
            apply_torque = 0

        # Keep inward stuck-torque mitigation AFTER envelope scaling and driver limits with zero subsequent clipping
        apply_torque = self.hca_mitigation.update(apply_torque, self.apply_torque_last)
        hca_enabled = apply_torque != 0
        self.apply_torque_last = apply_torque
        can_sends.append(self.CCS.create_steering_control(self.packer_pt, self.CAN.pt, apply_torque, hca_enabled))

      if self.CP.flags & VolkswagenFlags.STOCK_HCA_PRESENT:
        # Pacify VW Emergency Assist driver inactivity detection by changing its view of driver steering input torque
        # to the greatest of actual driver input or 2x openpilot's output (1x openpilot output is not enough to
        # consistently reset inactivity detection on straight level roads). See commaai/openpilot#23274 for background.
        safe_drv_tq = float(CS.out.steeringTorque) if math.isfinite(CS.out.steeringTorque) else 0.0
        ea_simulated_torque = float(np.clip(apply_torque * 2, -self.CCP.STEER_MAX, self.CCP.STEER_MAX))
        if abs(safe_drv_tq) > abs(ea_simulated_torque):
          ea_simulated_torque = safe_drv_tq
        can_sends.append(mqbcan.create_eps_update(self.packer_pt, self.CAN.cam, CS.eps_stock_values, ea_simulated_torque))

    # Emergency Assist intervention
    if self.CP.flags & VolkswagenFlags.MEB and self.CP.flags & VolkswagenFlags.STOCK_KLR_PRESENT:
      # send capacitive steering wheel hands-on message to keep ACC resume active and control Emergency Assist
      # MEB Emergency Assist brake jerks after 30s of continued hands-off time.
      # We send the stock wheeltouch message to start the stock DM timer when openpilot latches the critical driver monitoring alert
      if self.frame % self.CCP.KLR_01_STEP == 0:
        lat_active = CC.latActive and not CC.driverMonitoringEscalation
        can_sends.append(mebcan.create_capacitive_wheel_touch(self.packer_pt, self.CAN.cam, lat_active, CS.klr_stock_values))
        can_sends.append(mebcan.create_capacitive_wheel_touch(self.packer_pt, self.CAN.pt, lat_active, CS.klr_stock_values))

    # **** Acceleration Controls ******************************************** #

    if op_long_allowed:
      if self.frame % self.CCP.ACC_CONTROL_STEP == 0:
        if self.CP.flags & VolkswagenFlags.MEB:
          raw_accel = float(actuators.accel) if math.isfinite(actuators.accel) else 0.0
          accel = float(np.clip(raw_accel, self.CCP.ACCEL_MIN, self.CCP.ACCEL_MAX))
          accel, acc_status, acc_hold_type, braking_to_stop, leaving_standstill = self.meb_long_state.update(CS, CC, accel)
          can_sends.extend(mebcan.create_acc_accel_control(self.packer_pt, self.CAN.pt, self.CCP, CS.acc_type, CC.enabled,
                                                           accel, acc_status, acc_hold_type, braking_to_stop, leaving_standstill,
                                                           CS.out.vEgoRaw * CV.MS_TO_KPH, CS.travel_assist_available))

        else:
          effective_long_active = mqb_effective_long_active if self.CCS is mqbcan else bool(CC.longActive and not CS.out.gasPressed)
          stopping = effective_long_active and (actuators.longControlState == LongCtrlState.stopping)
          starting = effective_long_active and (
            actuators.longControlState == LongCtrlState.starting
            or (actuators.longControlState == LongCtrlState.pid and (CS.esp_hold_confirmation or CS.out.vEgo < 0.25))
          )
          esp_hold = effective_long_active and bool(CS.esp_hold_confirmation)
          gas_override = bool(CC.enabled and (CC.cruiseControl.override or raw_gas_pressed))
          if self.CCS is mqbcan:
            acc_control = self.CCS.acc_control_value(
              CS.out.cruiseState.available, CS.out.accFaulted, effective_long_active, gas_override=gas_override
            )
          else:
            acc_control = self.CCS.acc_control_value(CS.out.cruiseState.available, CS.out.accFaulted, effective_long_active)
          raw_accel = float(actuators.accel) if math.isfinite(actuators.accel) else 0.0
          accel = float(np.clip(raw_accel, self.CCP.ACCEL_MIN, self.CCP.ACCEL_MAX) if effective_long_active else 0.0)
          can_sends.extend(self.CCS.create_acc_accel_control(self.packer_pt, self.CAN.pt, CS.acc_type, effective_long_active, accel,
                                                             acc_control, stopping, starting, esp_hold))

        self.accel_last = accel

      if self.aeb_spoof_enabled and self.CCS is mqbcan:
        fcw_alert = hud_control.visualAlert == VisualAlert.fcw
        if self.frame % self.CCP.AEB_CONTROL_STEP == 0:
          can_sends.append(mqbcan.create_acc_10(self.packer_pt, self.CAN.pt, fcw_active=fcw_alert, aeb_active=False, accel=0.0))
        if self.frame % self.CCP.AEB_HUD_STEP == 0:
          can_sends.append(mqbcan.create_acc_15(self.packer_pt, self.CAN.pt, aeb_supported=False, fcw_active=fcw_alert))
        if self.frame % TESTER_PRESENT_STEP == 0:
          can_sends.append(make_tester_present_msg(RADAR_UDS_TX_ADDR, self.CAN.pt, suppress_response=True))
    elif uds_radar_reawakened:
      self.accel_last = 0.0

    # **** HUD Controls ***************************************************** #

    if self.frame % self.CCP.LDW_STEP == 0:
      hud_alert = 0
      if hud_control.visualAlert in (VisualAlert.steerRequired, VisualAlert.ldw):
        hud_alert = self.CCP.LDW_MESSAGES["laneAssistTakeOver"]
      can_sends.append(self.CCS.create_lka_hud_control(self.packer_pt, self.CAN.pt, CS.ldw_stock_values, CC.latActive,
                                                       CS.out.steeringPressed, hud_alert, hud_control))

    if hud_control.leadDistanceBars != self.lead_distance_bars_last:
      self.distance_bar_frame = self.frame

    if self.frame % self.CCP.ACC_HUD_STEP == 0 and op_long_allowed:
      if self.CP.flags & VolkswagenFlags.MEB:
        fcw_alert = hud_control.visualAlert == VisualAlert.fcw
        show_distance_bars = self.frame - self.distance_bar_frame < 400
        lead_distance = 0
        if hud_control.leadVisible and self.frame * DT_CTRL > 1.0:
          lead_distance = 8
        can_sends.append(mebcan.create_acc_hud_control(self.packer_pt, self.CAN.pt, self.meb_long_state.acc_status, hud_control.setSpeed * CV.MS_TO_KPH,
                                                       hud_control.leadVisible, hud_control.leadDistanceBars, show_distance_bars,
                                                       lead_distance, fcw_alert))

      else:
        lead_distance = 0
        if hud_control.leadVisible and (
          getattr(CS, "kombi_03_seen", False) or CS.upscale_lead_car_signal or self.frame * DT_CTRL > 1.0
        ):
          lead_distance = 512 if CS.upscale_lead_car_signal else 8
        if self.CCS is mqbcan:
          effective_long_active = mqb_effective_long_active
          gas_override = bool(CC.enabled and (CC.cruiseControl.override or raw_gas_pressed))
          acc_hud_status = self.CCS.acc_hud_status_value(
            CS.out.cruiseState.available, CS.out.accFaulted, effective_long_active, gas_override=gas_override
          )
        else:
          acc_hud_status = self.CCS.acc_hud_status_value(CS.out.cruiseState.available, CS.out.accFaulted, CC.longActive)
        # FIXME: PQ may need to use the on-the-wire mph/kmh toggle to fix rounding errors
        # FIXME: Detect clusters with vEgoCluster offsets and apply an identical vCruiseCluster offset
        set_speed = (hud_control.setSpeed * CV.MS_TO_KPH) if (math.isfinite(hud_control.setSpeed) and hud_control.setSpeed >= 0.0) else 327.36
        can_sends.append(self.CCS.create_acc_hud_control(self.packer_pt, self.CAN.pt, acc_hud_status, set_speed,
                                                         lead_distance, hud_control.leadDistanceBars))

    # **** Stock ACC Button Controls (Tier 3 GRA_ACC_01 Smart Speed & S&G) ** #

    gra_stock = CS.gra_stock_values if isinstance(CS.gra_stock_values, dict) else {"COUNTER": 0}
    gra_counter = int(gra_stock.get("COUNTER", 0))
    gra_send_ready = self.CP.pcmCruise and (gra_counter != self.gra_acc_counter_last)
    pcm_controls_allowed = bool(getattr(CS, "pcm_controls_allowed", False)) if is_mqb_platform else True
    resume_allowed = bool(
      pcm_controls_allowed
      and mqb_safety_rx_healthy
      and CC.enabled
      and CS.out.cruiseState.enabled
      and CS.out.cruiseState.available
      and not raw_gas_pressed
      and not CS.out.brakePressed
      and not CS.out.accFaulted
      and CS.out.canValid
    )

    if gra_send_ready:
      if self.CCS is mqbcan:
        gra_bus = self.CAN.ext if (self.CAN.ext % 4) in (0, 2) else self.CAN.pt
        if CC.cruiseControl.cancel:
          self.gra_button_pulse_ticks = 0
          self.gra_button_cooldown_ticks = 0
          self.gra_pulse_action = None
          can_sends.append(mqbcan.create_acc_buttons_control(self.packer_pt, gra_bus, gra_stock, cancel=True))

        elif CC.cruiseControl.resume and resume_allowed:
          if self.gra_pulse_action != "resume":
            self.gra_pulse_action = "resume"
            self.gra_button_pulse_ticks = 0
            self.gra_button_cooldown_ticks = 0
          if self.gra_button_cooldown_ticks > 0:
            self.gra_button_cooldown_ticks -= 1
          elif self.gra_button_pulse_ticks < 2:
            self.gra_button_pulse_ticks += 1
            if self.gra_button_pulse_ticks >= 2:
              self.gra_button_pulse_ticks = 0
              self.gra_button_cooldown_ticks = 3
            can_sends.append(mqbcan.create_acc_buttons_control(self.packer_pt, gra_bus, gra_stock, resume=True))

        elif (
          resume_allowed
          and math.isfinite(hud_control.setSpeed)
          and hud_control.setSpeed > 0
          and math.isfinite(CS.out.cruiseState.speed)
          and CS.out.cruiseState.speed > 0
        ):
          target_kph = max(GRA_MIN_TARGET_KPH, int(round(hud_control.setSpeed * CV.MS_TO_KPH)))
          current_kph = int(round(CS.out.cruiseState.speed * CV.MS_TO_KPH))
          delta_kph = target_kph - current_kph
          if delta_kph == 0:
            self.gra_button_pulse_ticks = 0
            self.gra_button_cooldown_ticks = 0
            self.gra_pulse_action = None
          else:
            desired_action = (
              "up10" if delta_kph >= 10 else
              "up1" if delta_kph > 0 else
              "down10" if delta_kph <= -10 else
              "down1"
            )
            if self.gra_pulse_action != desired_action:
              if self.gra_pulse_action == "resume":
                self.gra_button_cooldown_ticks = 0
              self.gra_pulse_action = desired_action
              self.gra_button_pulse_ticks = 0

            if self.gra_button_cooldown_ticks > 0:
              self.gra_button_cooldown_ticks -= 1
            else:
              tip_hoch = delta_kph > 0
              tip_runter = delta_kph < 0
              tip_stufe_2 = abs(delta_kph) >= 10
              self.gra_button_pulse_ticks += 1
              if self.gra_button_pulse_ticks >= 2:
                self.gra_button_pulse_ticks = 0
                self.gra_button_cooldown_ticks = 4
              can_sends.append(
                mqbcan.create_acc_buttons_control(
                  self.packer_pt,
                  gra_bus,
                  gra_stock,
                  tip_hoch=tip_hoch,
                  tip_runter=tip_runter,
                  tip_stufe_2=tip_stufe_2,
                )
              )
        else:
          self.gra_button_pulse_ticks = 0
          self.gra_button_cooldown_ticks = 0
          self.gra_pulse_action = None

      elif CC.cruiseControl.cancel or (CC.cruiseControl.resume and resume_allowed):
        can_sends.append(self.CCS.create_acc_buttons_control(
          self.packer_pt,
          self.CAN.ext,
          gra_stock,
          cancel=CC.cruiseControl.cancel,
          resume=CC.cruiseControl.resume and resume_allowed,
        ))

    new_actuators = actuators.as_builder()
    new_actuators.torque = self.apply_torque_last / self.CCP.STEER_MAX
    new_actuators.torqueOutputCan = self.apply_torque_last
    new_actuators.curvature = self.apply_curvature_last
    new_actuators.accel = self.accel_last

    self.lead_distance_bars_last = hud_control.leadDistanceBars
    self.gra_acc_counter_last = gra_counter
    self.frame += 1
    return new_actuators, can_sends
