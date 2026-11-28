import math
from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.interfaces import CarStateBase
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.volkswagen import mqbcan
from opendbc.car.volkswagen.values import CAR, DBC, CanBus, NetworkLocation, TransmissionType, GearShifter, \
                                                      CarControllerParams, VolkswagenFlags

ButtonType = structs.CarState.ButtonEvent.Type

_MQB_SAFETY_RX_MAX_COUNTERS: dict[int, int | None] = {
  0x0B2: None,  # MSG_ESP_19
  0x09F: 15,    # MSG_LH_EPS_03
  0x106: 15,    # MSG_ESP_05
  0x120: 15,    # MSG_TSK_06
  0x121: 15,    # MSG_MOTOR_20
  0x3BE: None,  # MSG_MOTOR_14
  0x12B: 15,    # MSG_GRA_ACC_01
}


_MQB_SAFETY_RX_MAX_LAG_NS = 950_000_000  # 0.95s (< 1.00s Panda safety_tick lag threshold)


class CarState(CarStateBase):
  def __init__(self, CP):
    super().__init__(CP)
    self.frame = 0
    self.eps_init_complete = False
    self.tsk_recovery_timer = 0
    self.hca_override_recovery_frames = 0
    self.CCP = CarControllerParams(CP)
    self.CAN = CanBus(CP)
    self.button_states = {button.event_type: False for button in self.CCP.BUTTONS}
    self.esp_hold_confirmation = False
    self.esp_standstill = False
    self.kombi_03_seen = False
    self.upscale_lead_car_signal = False
    self.eps_stock_values = {}
    self.ldw_stock_values = {}
    self.gra_stock_values = {"COUNTER": 0}
    self.klr_stock_values = {}
    self.acc_type = 2 if (CP.openpilotLongitudinalControl or CP.carFingerprint == CAR.AUDI_Q3_MK2) else 0
    self._radar_was_none = self.CAN.radar is None
    self._acc_06_baseline_last_ts = -1
    self._acc_06_baseline_first_seen = 0
    self._acc_06_pt_collision_count = 0
    self.uds_radar_reawakened = False
    self.mqb_safety_rx_healthy = False
    self.pcm_controls_allowed = False
    self.panda_op_controls_allowed = True
    self.panda_alka_allowed = False
    self._op_disengaged_latch = False
    self._pcm_acc_main_on = False
    self._pcm_vehicle_moving = False
    self._pcm_cruise_engaged_prev = False
    self._pcm_gas_pressed = False
    self._pcm_brake_switch = False
    self._pcm_brake_pressure = False
    self._pcm_brake_prev = False
    self._gra_set_prev = False
    self._gra_resume_prev = False
    self._pcm_rx_cnt_state: dict[int, tuple[int, int]] = {}
    self._pcm_rx_valid: dict[int, bool] = {}
    self._pcm_rx_last_ts: dict[int, int] = {}
    self._first_pt_rx_ts: int | None = None
    self._latest_rx_ts: int | None = None
    self._first_pt_rx_seen = False
    self._empty_raw_updates = 0
    self._pcm_can_valid_seen = False
    self._pcm_raw_step_done = False
    self.travel_assist_available = False
    self.curvature_meas = 0.

  def _compute_mqb_safety_rx_healthy(self, ref_ts_ns: int | None) -> bool:
    if not self._pcm_rx_valid or self._empty_raw_updates >= 95:
      return False
    if any(not v for v in self._pcm_rx_valid.values()):
      return False
    if ref_ts_ns is not None and ref_ts_ns >= 0:
      for last_ts in self._pcm_rx_last_ts.values():
        if (ref_ts_ns - last_ts) > _MQB_SAFETY_RX_MAX_LAG_NS:
          return False
      if (
        self._first_pt_rx_ts is not None
        and (ref_ts_ns - self._first_pt_rx_ts) > _MQB_SAFETY_RX_MAX_LAG_NS
        and len(self._pcm_rx_valid) < len(_MQB_SAFETY_RX_MAX_COUNTERS)
      ):
        return False
    return True

  def update_mqb_pcm_from_raw_packets(self, can_packets) -> None:
    pt_bus = CanBus(self.CP).pt
    entries = (
      can_packets if (can_packets and isinstance(can_packets[0], (list, tuple)))
      else ([can_packets] if can_packets else [])
    )
    saw_whitelisted_pt = False
    for entry in entries:
      entry_ts: int | None = None
      if len(entry) >= 1 and isinstance(entry[0], (int, float)):
        entry_ts = int(entry[0])
        if entry_ts >= 0:
          self._latest_rx_ts = entry_ts
      frames = entry[1] if len(entry) >= 2 else ()
      for msg in frames:
        addr, dat, src = msg
        whitelisted = (src == pt_bus and len(dat) == 8 and addr in _MQB_SAFETY_RX_MAX_COUNTERS)
        valid = True
        if whitelisted:
          saw_whitelisted_pt = True
          self._first_pt_rx_seen = True
          self._empty_raw_updates = 0
          if entry_ts is not None and entry_ts >= 0:
            if self._first_pt_rx_ts is None:
              self._first_pt_rx_ts = entry_ts
            self._pcm_rx_last_ts[addr] = entry_ts

          max_cnt = _MQB_SAFETY_RX_MAX_COUNTERS[addr]
          if max_cnt is not None:
            valid_crc = mqbcan.volkswagen_mqb_meb_checksum(addr, None, bytearray(dat)) == dat[0]
            cnt = dat[1] & 0x0F
            last_cnt, wrong_cnt = self._pcm_rx_cnt_state.get(addr, (0, 0))
            expected_cnt = (last_cnt + 1) % (max_cnt + 1)
            wrong_cnt = min(5, max(0, wrong_cnt + (-1 if cnt == expected_cnt else 1)))
            self._pcm_rx_cnt_state[addr] = (cnt, wrong_cnt)
            valid = bool(valid_crc and wrong_cnt < 5)

          self._pcm_rx_valid[addr] = valid
          if not valid:
            self.pcm_controls_allowed = False
            self._op_disengaged_latch = True
            self._pcm_acc_main_on = False
          else:
            if addr == 0x0B2:  # ESP_19 wheel speeds
              self._pcm_vehicle_moving = any(int.from_bytes(dat[i:i + 2], "little") > 0 for i in range(0, 8, 2))
            elif addr == 0x120:  # TSK_06
              tsk_status = dat[3] & 0x07
              cruise_engaged = tsk_status in (3, 4, 5)
              acc_main_on_cand = cruise_engaged or (tsk_status == 2)
              rx_healthy_now = self._compute_mqb_safety_rx_healthy(entry_ts)
              self._pcm_acc_main_on = bool(acc_main_on_cand and rx_healthy_now)
              if not self.CP.openpilotLongitudinalControl:
                if not cruise_engaged:
                  self.pcm_controls_allowed = False
                if cruise_engaged and not self._pcm_cruise_engaged_prev and rx_healthy_now:
                  self.pcm_controls_allowed = True
                self._pcm_cruise_engaged_prev = cruise_engaged
              if not self._pcm_acc_main_on:
                self.pcm_controls_allowed = False
                self._op_disengaged_latch = True
            elif addr == 0x12B:  # GRA_ACC_01 (Set bit 16, Resume bit 19, Cancel bit 13)
              if self.CP.openpilotLongitudinalControl:
                set_btn = bool(dat[2] & 0x01)
                res_btn = bool((dat[2] >> 3) & 0x01)
                if (self._gra_set_prev and not set_btn) or (self._gra_resume_prev and not res_btn):
                  if self._pcm_acc_main_on and self._compute_mqb_safety_rx_healthy(entry_ts):
                    self._op_disengaged_latch = False
                  else:
                    self._op_disengaged_latch = True
                self._gra_set_prev = set_btn
                self._gra_resume_prev = res_btn
              if (dat[1] >> 5) & 0x01:
                self.pcm_controls_allowed = False
                self._op_disengaged_latch = True
            elif addr == 0x121:  # Motor_20.MO_Fahrpedalrohwert_01
              self._pcm_gas_pressed = ((int.from_bytes(dat[0:4], "little") >> 12) & 0xFF) != 0
            elif addr == 0x3BE:  # Motor_14.MO_Fahrer_bremst (bit 28)
              self._pcm_brake_switch = bool((dat[3] >> 4) & 0x01)
            elif addr == 0x106:  # ESP_05.ESP_Fahrer_bremst (bit 26)
              self._pcm_brake_pressure = bool((dat[3] >> 2) & 0x01)

        brake_pressed = self._pcm_brake_switch or self._pcm_brake_pressure
        if brake_pressed and (not self._pcm_brake_prev or self._pcm_vehicle_moving):
          self.pcm_controls_allowed = False
          self._op_disengaged_latch = True
        self._pcm_brake_prev = brake_pressed

    if not saw_whitelisted_pt and self._first_pt_rx_seen:
      self._empty_raw_updates += 1

    self.mqb_safety_rx_healthy = self._compute_mqb_safety_rx_healthy(self._latest_rx_ts)
    if not self.mqb_safety_rx_healthy:
      self.pcm_controls_allowed = False
      self._op_disengaged_latch = True
      self._pcm_acc_main_on = False

    self.panda_alka_allowed = bool(self.mqb_safety_rx_healthy and self._pcm_acc_main_on and self._pcm_vehicle_moving)
    self.panda_op_controls_allowed = bool(
      self.mqb_safety_rx_healthy and self._pcm_acc_main_on and not self._op_disengaged_latch
    )
    self._pcm_raw_step_done = True

  @staticmethod
  def _dedupe_parsers(parsers) -> list[CANParser]:
    out: list[CANParser] = []
    seen_ids: set[int] = set()
    for cp in parsers:
      if cp is not None and id(cp) not in seen_ids:
        seen_ids.add(id(cp))
        out.append(cp)
    return out

  @classmethod
  def _get_fresh_msg_vl(cls, parsers, msg_name: str, max_age_nanos: int = 1_000_000_000):
    best_cp = None
    best_ts = -1
    for cp in cls._dedupe_parsers(parsers):
      msg = cp.dbc.name_to_msg.get(msg_name)
      if msg is None:
        continue
      st = cp.message_states.get(msg.address)
      if st is None or not st.timestamps:
        continue
      last_ts = st.timestamps[-1]
      ref_ts = max(cp._last_update_nanos, last_ts)
      if ref_ts - last_ts > max_age_nanos:
        continue
      if last_ts > best_ts:
        best_ts = last_ts
        best_cp = cp
    return best_cp.vl[msg_name] if best_cp is not None else None

  def update_button_enable(self, buttonEvents: list[structs.CarState.ButtonEvent]):
    if not self.CP.pcmCruise:
      for b in buttonEvents:
        # Enable OP long on falling edge of enable buttons
        if b.type in (ButtonType.setCruise, ButtonType.resumeCruise) and not b.pressed:
          return True
    return False

  def create_button_events(self, pt_cp, buttons):
    button_events = []

    for button in buttons:
      state = pt_cp.vl[button.can_addr][button.can_msg] in button.values
      if self.button_states[button.event_type] != state:
        event = structs.CarState.ButtonEvent()
        event.type = button.event_type
        event.pressed = state
        button_events.append(event)
      self.button_states[button.event_type] = state

    return button_events

  def update(self, can_parsers) -> structs.CarState:
    pt_cp = can_parsers[Bus.pt]
    cam_cp = can_parsers[Bus.cam]
    ext_cp = pt_cp if self.CP.networkLocation == NetworkLocation.fwdCamera else cam_cp
    alt_cp = can_parsers[Bus.alt]

    if self.CP.flags & VolkswagenFlags.PQ:
      return self.update_pq(pt_cp, cam_cp, ext_cp)
    elif self.CP.flags & VolkswagenFlags.MLB:
      return self.update_mlb(pt_cp, cam_cp, ext_cp, alt_cp)
    elif self.CP.flags & VolkswagenFlags.MEB:
      return self.update_meb(pt_cp, cam_cp, ext_cp)
    else:
      return self.update_mqb(pt_cp, cam_cp, ext_cp, alt_cp)

  def update_mqb(self, pt_cp, cam_cp, ext_cp, alt_cp=None) -> structs.CarState:
    ret = structs.CarState()
    can_bus = CanBus(self.CP)

    if self.CP.transmissionType == TransmissionType.direct:
      ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(pt_cp.vl["Motor_EV_01"]["MO_Waehlpos"], None))
    elif self.CP.transmissionType == TransmissionType.manual:
      if bool(pt_cp.vl["Gateway_72"]["BCM1_Rueckfahrlicht_Schalter"]):
        ret.gearShifter = GearShifter.reverse
      else:
        ret.gearShifter = GearShifter.drive
    else:
      ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(pt_cp.vl["Gateway_73"]["GE_Fahrstufe"], None))

    kombi_03 = self._get_fresh_msg_vl((pt_cp, cam_cp, alt_cp), "Kombi_03")
    if kombi_03 is not None:
      self.kombi_03_seen = True
      self.upscale_lead_car_signal = bool(kombi_03["KBI_Variante"])  # Analog vs digital Virtual Cockpit
    elif self.CP.flags & VolkswagenFlags.KOMBI_PRESENT:
      self.upscale_lead_car_signal = bool(pt_cp.vl["Kombi_03"]["KBI_Variante"])

    self.parse_wheel_speeds(ret,
      pt_cp.vl["ESP_19"]["ESP_VL_Radgeschw_02"],
      pt_cp.vl["ESP_19"]["ESP_VR_Radgeschw_02"],
      pt_cp.vl["ESP_19"]["ESP_HL_Radgeschw_02"],
      pt_cp.vl["ESP_19"]["ESP_HR_Radgeschw_02"],
    )

    if self.CP.flags & VolkswagenFlags.STOCK_HCA_PRESENT:
      ret.carFaultedNonCritical = bool(cam_cp.vl["HCA_01"]["EA_Ruckfreigabe"]) or cam_cp.vl["HCA_01"]["EA_ACC_Sollstatus"] > 0  # EA

    brake_pedal_pressed = bool(pt_cp.vl["Motor_14"]["MO_Fahrer_bremst"])
    brake_pressure_detected = bool(pt_cp.vl["ESP_05"]["ESP_Fahrer_bremst"])
    ret.brakePressed = brake_pedal_pressed or brake_pressure_detected
    ret.parkingBrake = bool(pt_cp.vl["Kombi_01"]["KBI_Handbremse"])  # FIXME: need to include an EPB check as well

    ret.doorOpen = any([pt_cp.vl["Gateway_72"]["ZV_FT_offen"],
                        pt_cp.vl["Gateway_72"]["ZV_BT_offen"],
                        pt_cp.vl["Gateway_72"]["ZV_HFS_offen"],
                        pt_cp.vl["Gateway_72"]["ZV_HBFS_offen"],
                        pt_cp.vl["Gateway_72"]["ZV_HD_offen"]])

    # Multi-bus SWA_01 (0x30F) Blind Spot Monitor / Side Assist across pt, alt, and cam
    preferred_bsm_cp = (
      pt_cp if can_bus.bsm == can_bus.pt else
      alt_cp if (alt_cp is not None and can_bus.bsm == can_bus.alt) else
      cam_cp if can_bus.bsm == can_bus.cam else
      ext_cp
    )
    swa_01 = self._get_fresh_msg_vl((preferred_bsm_cp, pt_cp, alt_cp, cam_cp), "SWA_01")
    if swa_01 is not None and ((self.CP.flags & VolkswagenFlags.HAS_BSM) or self.CP.carFingerprint == CAR.AUDI_Q3_MK2):
      # Infostufe: BSM LED on, Warnung: BSM LED flashing
      ret.leftBlindspot = bool(swa_01["SWA_Infostufe_SWA_li"]) or bool(swa_01["SWA_Warnung_SWA_li"])
      ret.rightBlindspot = bool(swa_01["SWA_Infostufe_SWA_re"]) or bool(swa_01["SWA_Warnung_SWA_re"])

    # Multi-topology radar signal resolution (T1 Bus 0, T2/T4 Bus 2, T3 Bus 1, T5 Bus 0, or None when radarless / Tier 2 UDS silenced)
    if can_bus.radar is None:
      ret.stockFcw = False
      ret.stockAeb = False
      self.acc_type = 2
      acc_limiter_mode = False
      cruise_speed_kph = 0.0
      acc_06_state = pt_cp.message_states.get(0x122)
      if acc_06_state is not None:
        has_new_ts = bool(acc_06_state.timestamps) and acc_06_state.timestamps[-1] > self._acc_06_baseline_last_ts
        has_new_first_seen = (
          acc_06_state.first_seen_nanos > self._acc_06_baseline_first_seen
          and (self._radar_was_none or self._acc_06_baseline_last_ts < 0)
        )
        if has_new_ts or acc_06_state.counter_fail > 0 or has_new_first_seen:
          self.uds_radar_reawakened = True
        # Prevent rogue/static 0x122 frames from tripping counter_fail >= MAX_BAD_COUNTER and masking accFaulted with canError
        acc_06_state.counter_fail = 0
    else:
      self._radar_was_none = False
      acc_06_pt_state = pt_cp.message_states.get(0x122)
      if acc_06_pt_state is not None:
        if (
          self.CP.openpilotLongitudinalControl
          and can_bus.radar != can_bus.pt
          and acc_06_pt_state.timestamps
          and self._acc_06_baseline_last_ts >= 0
          and acc_06_pt_state.timestamps[-1] > self._acc_06_baseline_last_ts
        ):
          self._acc_06_pt_collision_count += 1
          if self._acc_06_pt_collision_count >= 5:
            self.uds_radar_reawakened = True
        if acc_06_pt_state.timestamps:
          self._acc_06_baseline_last_ts = acc_06_pt_state.timestamps[-1]
        self._acc_06_baseline_first_seen = acc_06_pt_state.first_seen_nanos
        acc_06_pt_state.counter_fail = 0
      preferred_radar_cp = (
        alt_cp if (alt_cp is not None and can_bus.radar == can_bus.alt) else
        cam_cp if can_bus.radar == can_bus.cam else
        pt_cp
      )
      radar_parsers = (preferred_radar_cp, ext_cp, cam_cp, alt_cp, pt_cp)

      acc_10 = self._get_fresh_msg_vl(radar_parsers, "ACC_10")
      if acc_10 is not None:
        ret.stockFcw = bool(acc_10["AWV2_Freigabe"])
        ret.stockAeb = bool(acc_10["ANB_Teilbremsung_Freigabe"]) or bool(acc_10["ANB_Zielbremsung_Freigabe"])

      acc_06 = self._get_fresh_msg_vl(radar_parsers, "ACC_06")
      if acc_06 is not None:
        raw_acc_type = int(acc_06["ACC_Typ"])
        if raw_acc_type != 0 or self.CP.transmissionType == TransmissionType.manual:
          self.acc_type = raw_acc_type
        elif self.CP.openpilotLongitudinalControl or self.CP.carFingerprint == CAR.AUDI_Q3_MK2:
          self.acc_type = 2
        else:
          self.acc_type = raw_acc_type
      elif self.CP.openpilotLongitudinalControl or self.CP.carFingerprint == CAR.AUDI_Q3_MK2:
        self.acc_type = 2

      acc_02 = self._get_fresh_msg_vl(radar_parsers, "ACC_02")
      if acc_02 is not None:
        acc_limiter_mode = acc_02["ACC_Gesetzte_Zeitluecke"] == 0
        cruise_speed_kph = float(acc_02["ACC_Wunschgeschw_02"])
      else:
        acc_limiter_mode = False
        cruise_speed_kph = 0.0

    self.esp_hold_confirmation = bool(pt_cp.vl["ESP_21"]["ESP_Haltebestaetigung"])
    speed_limiter_mode = bool(pt_cp.vl["TSK_06"]["TSK_Limiter_ausgewaehlt"])

    ret.cruiseState.available = pt_cp.vl["TSK_06"]["TSK_Status"] in (2, 3, 4, 5)
    ret.cruiseState.enabled = pt_cp.vl["TSK_06"]["TSK_Status"] in (3, 4, 5)
    ret.cruiseState.speed = cruise_speed_kph * CV.KPH_TO_MS if self.CP.pcmCruise else 0.0
    ret.accFaulted = bool(pt_cp.vl["TSK_06"]["TSK_Status"] in (6, 7) or self.uds_radar_reawakened)

    ret.leftBlinker = bool(pt_cp.vl["Blinkmodi_02"]["Comfort_Signal_Left"])
    ret.rightBlinker = bool(pt_cp.vl["Blinkmodi_02"]["Comfort_Signal_Right"])

    # Shared logic
    ret.vEgoCluster = pt_cp.vl["Kombi_01"]["KBI_angez_Geschw"] * CV.KPH_TO_MS

    self.parse_mlb_mqb_steering_state(ret, pt_cp)

    ret.gasPressed = pt_cp.vl["Motor_20"]["MO_Fahrpedalrohwert_01"] > 0
    ret.espActive = bool(pt_cp.vl["ESP_21"]["ESP_Eingriff"])
    ret.espDisabled = pt_cp.vl["ESP_21"]["ESP_Tastung_passiv"] != 0
    ret.seatbeltUnlatched = pt_cp.vl["Airbag_02"]["AB_Gurtschloss_FA"] != 3

    ret.standstill = ret.vEgoRaw == 0
    ret.cruiseState.standstill = self.CP.pcmCruise and self.esp_hold_confirmation
    ret.cruiseState.nonAdaptive = acc_limiter_mode or speed_limiter_mode
    if ret.cruiseState.speed > 90:
      ret.cruiseState.speed = 0

    self.eps_stock_values = pt_cp.vl["LH_EPS_03"]
    ldw_02 = self._get_fresh_msg_vl((cam_cp,), "LDW_02") if self.CP.networkLocation == NetworkLocation.fwdCamera else None
    self.ldw_stock_values = ldw_02 if ldw_02 is not None else {}
    self.gra_stock_values = pt_cp.vl["GRA_ACC_01"]

    if not self._pcm_raw_step_done:
      cruise_engaged = bool(ret.cruiseState.enabled)
      cruise_available = bool(ret.cruiseState.available)
      gra_dict = self.gra_stock_values if isinstance(self.gra_stock_values, dict) else {}
      gra_cancel = bool(gra_dict.get("GRA_Abbrechen", 0))
      set_btn = bool(gra_dict.get("GRA_Tip_Setzen", 0))
      res_btn = bool(gra_dict.get("GRA_Tip_Wiederaufnahme", 0))
      vehicle_moving = bool(ret.vEgoRaw > 0)
      if (self._gra_set_prev and not set_btn) or (self._gra_resume_prev and not res_btn):
        self._op_disengaged_latch = not cruise_available
      self._gra_set_prev = set_btn
      self._gra_resume_prev = res_btn
      if not cruise_engaged or not cruise_available:
        self.pcm_controls_allowed = False
      elif cruise_engaged and not self._pcm_cruise_engaged_prev and not ret.brakePressed and not gra_cancel:
        self.pcm_controls_allowed = True
      self._pcm_cruise_engaged_prev = cruise_engaged
      if not cruise_available or gra_cancel or (ret.brakePressed and (not self._pcm_brake_prev or vehicle_moving)):
        self.pcm_controls_allowed = False
        self._op_disengaged_latch = True
      self._pcm_brake_prev = bool(ret.brakePressed)
      self._pcm_gas_pressed = bool(ret.gasPressed)
      self._pcm_acc_main_on = cruise_available
      self._pcm_vehicle_moving = vehicle_moving
      self.mqb_safety_rx_healthy = not bool(ret.accFaulted)
      self.panda_alka_allowed = bool(self.mqb_safety_rx_healthy and cruise_available and vehicle_moving)
      self.panda_op_controls_allowed = bool(
        self.mqb_safety_rx_healthy and cruise_available and not self._op_disengaged_latch
      )

    raw_tracked = self._pcm_raw_step_done
    self._pcm_raw_step_done = False
    if ret.accFaulted:
      self.pcm_controls_allowed = False
      self._op_disengaged_latch = True
      self.panda_op_controls_allowed = False
    elif (not raw_tracked or self._pcm_can_valid_seen) and (not ret.cruiseState.enabled or not ret.cruiseState.available):
      self.pcm_controls_allowed = False
    if (not raw_tracked or self._pcm_can_valid_seen) and not ret.cruiseState.available:
      self._op_disengaged_latch = True
      self.panda_op_controls_allowed = False
    if (
      ((not raw_tracked or self._pcm_can_valid_seen) and not ret.cruiseState.available)
      or (self._pcm_can_valid_seen and ret.vEgoRaw <= 0)
      or self.uds_radar_reawakened
    ):
      self.panda_alka_allowed = False

    ret.buttonEvents = self.create_button_events(pt_cp, self.CCP.BUTTONS)

    ret.lowSpeedAlert = self.update_low_speed_alert(ret.vEgo)

    self.frame += 1
    return ret

  def update_pq(self, pt_cp, cam_cp, ext_cp) -> structs.CarState:
    ret = structs.CarState()

    # vEgo obtained from Bremse_1 vehicle speed rather than Bremse_3 wheel speeds because Bremse_3 isn't present on NSF
    ret.vEgoRaw = pt_cp.vl["Bremse_1"]["BR1_Rad_kmh"] * CV.KPH_TO_MS
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)
    ret.standstill = ret.vEgoRaw == 0

    # Update EPS position and state info. For signed values, VW sends the sign in a separate signal.
    ret.steeringAngleDeg = pt_cp.vl["Lenkhilfe_3"]["LH3_BLW"] * (1, -1)[int(pt_cp.vl["Lenkhilfe_3"]["LH3_BLWSign"])]
    ret.steeringRateDeg = pt_cp.vl["Lenkwinkel_1"]["LW1_Lenk_Gesch"] * (1, -1)[int(pt_cp.vl["Lenkwinkel_1"]["LW1_Gesch_Sign"])]
    ret.steeringTorque = pt_cp.vl["Lenkhilfe_3"]["LH3_LM"] * (1, -1)[int(pt_cp.vl["Lenkhilfe_3"]["LH3_LMSign"])]
    ret.steeringPressed = abs(ret.steeringTorque) > self.CCP.STEER_DRIVER_ALLOWANCE
    hca_status = self.CCP.hca_status_values.get(pt_cp.vl["Lenkhilfe_2"]["LH2_Sta_HCA"])
    ret.steerFaultTemporary, ret.steerFaultPermanent = self.update_hca_state(hca_status)

    # Update gas, brakes, and gearshift.
    ret.gasPressed = pt_cp.vl["Motor_3"]["MO3_Pedalwert"] > 0
    ret.brakePressed = bool(pt_cp.vl["Motor_2"]["MO2_BLS"])
    ret.parkingBrake = bool(pt_cp.vl["Kombi_1"]["Bremsinfo"])

    # Update gear and/or clutch position data.
    if self.CP.transmissionType == TransmissionType.automatic:
      ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(pt_cp.vl["Getriebe_1"]["GE1_Wahl_Pos"], None))
    elif self.CP.transmissionType == TransmissionType.manual:
      reverse_light = bool(pt_cp.vl["Gate_Komf_1"]["GK1_Rueckfahr"])
      if reverse_light:
        ret.gearShifter = GearShifter.reverse
      else:
        ret.gearShifter = GearShifter.drive

    # Update door and trunk/hatch lid open status.
    ret.doorOpen = any([pt_cp.vl["Gate_Komf_1"]["GK1_Fa_Tuerkont"],
                        pt_cp.vl["Gate_Komf_1"]["BSK_BT_geoeffnet"],
                        pt_cp.vl["Gate_Komf_1"]["BSK_HL_geoeffnet"],
                        pt_cp.vl["Gate_Komf_1"]["BSK_HR_geoeffnet"],
                        pt_cp.vl["Gate_Komf_1"]["BSK_HD_Hauptraste"]])

    # Update seatbelt fastened status.
    ret.seatbeltUnlatched = not bool(pt_cp.vl["Airbag_1"]["Gurtschalter_Fahrer"])

    # Consume blind-spot monitoring info/warning LED states, if available.
    # Infostufe: BSM LED on, Warnung: BSM LED flashing
    if self.CP.flags & VolkswagenFlags.HAS_BSM:
      ret.leftBlindspot = bool(ext_cp.vl["SWA_1"]["SWA_Infostufe_SWA_li"]) or bool(ext_cp.vl["SWA_1"]["SWA_Warnung_SWA_li"])
      ret.rightBlindspot = bool(ext_cp.vl["SWA_1"]["SWA_Infostufe_SWA_re"]) or bool(ext_cp.vl["SWA_1"]["SWA_Warnung_SWA_re"])

    # Consume factory LDW data relevant for factory SWA (Lane Change Assist)
    # and capture it for forwarding to the blind spot radar controller
    self.ldw_stock_values = cam_cp.vl["LDW_Status"] if self.CP.networkLocation == NetworkLocation.fwdCamera else {}

    # Stock FCW is considered active if the release bit for brake-jerk warning
    # is set. Stock AEB considered active if the partial braking or target
    # braking release bits are set.
    # Refer to VW Self Study Program 890253: Volkswagen Driver Assistance
    # Systems, chapters on Front Assist with Braking and City Emergency
    # Braking for the 2016 Passat NMS
    # TODO: deferred until we can collect data on pre-MY2016 behavior, AWV message may be shorter with fewer signals
    ret.stockFcw = False
    ret.stockAeb = False

    # Update ACC radar status.
    self.acc_type = ext_cp.vl["ACC_System"]["ACS_Typ_ACC"]
    ret.cruiseState.available = bool(pt_cp.vl["Motor_5"]["MO5_GRA_Hauptsch"])
    ret.cruiseState.enabled = pt_cp.vl["Motor_2"]["MO2_Sta_GRA"] in (1, 2)
    if self.CP.pcmCruise:
      ret.accFaulted = ext_cp.vl["ACC_GRA_Anzeige"]["ACA_StaACC"] in (6, 7)
    else:
      ret.accFaulted = pt_cp.vl["Motor_2"]["MO2_Sta_GRA"] == 3

    # Update ACC setpoint. When the setpoint reads as 255, the driver has not
    # yet established an ACC setpoint, so treat it as zero.
    ret.cruiseState.speed = ext_cp.vl["ACC_GRA_Anzeige"]["ACA_V_Wunsch"] * CV.KPH_TO_MS
    if ret.cruiseState.speed > 70:  # 255 kph in m/s == no current setpoint
      ret.cruiseState.speed = 0

    # Update button states for turn signals and ACC controls, capture all ACC button state/config for passthrough
    ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_stalk(300, pt_cp.vl["Gate_Komf_1"]["GK1_Blinker_li"],
                                                                            pt_cp.vl["Gate_Komf_1"]["GK1_Blinker_re"])
    ret.buttonEvents = self.create_button_events(pt_cp, self.CCP.BUTTONS)
    self.gra_stock_values = pt_cp.vl["GRA_Neu"]

    # Additional safety checks performed in CarInterface.
    ret.espDisabled = bool(pt_cp.vl["Bremse_1"]["BR1_ESPASR_passive"])

    ret.lowSpeedAlert = self.update_low_speed_alert(ret.vEgo)

    self.frame += 1
    return ret

  def update_meb(self, pt_cp, cam_cp, ext_cp) -> structs.CarState:
    ret = structs.CarState()

    self.parse_wheel_speeds(ret,
      pt_cp.vl["ESC_51"]["VL_Radgeschw"],
      pt_cp.vl["ESC_51"]["VR_Radgeschw"],
      pt_cp.vl["ESC_51"]["HL_Radgeschw"],
      pt_cp.vl["ESC_51"]["HR_Radgeschw"],
    )
    ret.standstill = ret.vEgoRaw == 0

    # Update EPS position and state info. For signed values, VW sends the sign in a separate signal.
    ret.steeringAngleDeg = pt_cp.vl["LWI_01"]["LWI_Lenkradwinkel"] * (1, -1)[int(pt_cp.vl["LWI_01"]["LWI_VZ_Lenkradwinkel"])]
    ret.steeringRateDeg = pt_cp.vl["LWI_01"]["LWI_Lenkradw_Geschw"] * (1, -1)[int(pt_cp.vl["LWI_01"]["LWI_VZ_Lenkradw_Geschw"])]
    ret.steeringTorque = pt_cp.vl["LH_EPS_03"]["EPS_Lenkmoment"] * (1, -1)[int(pt_cp.vl["LH_EPS_03"]["EPS_VZ_Lenkmoment"])]
    ret.steeringPressed = self.update_steering_pressed(abs(ret.steeringTorque) > self.CCP.STEER_DRIVER_ALLOWANCE, 5)
    self.curvature_meas = -pt_cp.vl["QFK_01"]["Curvature"] * (1, -1)[int(pt_cp.vl["QFK_01"]["Curvature_VZ"])]
    ret.yawRate = -pt_cp.vl["ESC_50"]["Yaw_Rate"] * (1, -1)[int(pt_cp.vl["ESC_50"]["Yaw_Rate_Sign"])] * CV.DEG_TO_RAD

    if self.CP.flags & VolkswagenFlags.ALT_GEAR:
      ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(pt_cp.vl["Gateway_73"]["GE_Fahrstufe"], None))
    else:
      ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(pt_cp.vl["Getriebe_11"]["GE_Fahrstufe"], None))
    in_drive = ret.gearShifter == GearShifter.drive

    hca_status = self.CCP.hca_status_values.get(pt_cp.vl["QFK_01"]["LatCon_HCA_Status"])
    ret.steerFaultTemporary, ret.steerFaultPermanent = self.update_hca_state(hca_status, in_drive)

    ret.carFaultedNonCritical = cam_cp.vl["EA_01"]["EA_Funktionsstatus"] in (3, 4, 5, 6)

    ret.gasPressed = pt_cp.vl["Motor_51"]["Accel_Pedal_Pressure"] > 0
    ret.brakePressed = bool(pt_cp.vl["Motor_14"]["MO_Fahrer_bremst"])
    ret.parkingBrake = pt_cp.vl["ESC_50"]["EPB_Status"] in (1, 4)  # EPB closing or closed
    ret.seatbeltUnlatched = pt_cp.vl["Airbag_02"]["AB_Gurtschloss_FA"] != 3
    doors = pt_cp.vl["ZV_02"] if bool(pt_cp.vl["Gateway_72"]["ZV_02_alt"]) else pt_cp.vl["Gateway_72"]
    ret.doorOpen = any([doors["ZV_FT_offen"],
                        doors["ZV_BT_offen"],
                        doors["ZV_HFS_offen"],
                        doors["ZV_HBFS_offen"],
                        doors["ZV_HD_offen"]])
    ret.espDisabled = bool(pt_cp.vl["ESP_21"]["ESP_Tastung_passiv"])
    ret.espActive = bool(pt_cp.vl["ESP_21"]["ESP_Eingriff"])

    self.acc_type = ext_cp.vl["ACC_18"]["ACC_Typ"]
    self.esp_standstill = bool(pt_cp.vl["ESC_50"]["Standstill"])
    if self.CP.flags & VolkswagenFlags.MEB_GEN2:
      self.esp_hold_confirmation = pt_cp.vl["VMM_02"]["HMS_Status"] == 1
    else:
      self.esp_hold_confirmation = self.esp_standstill
    self.travel_assist_available = bool(cam_cp.vl["TA_01"]["Travel_Assist_Available"])
    ret.stockFcw = bool(ext_cp.vl["AWV_03"]["FCW_Active"])
    ret.stockAeb = bool(ext_cp.vl["AWV_03"]["AEB_Active"])

    ret.cruiseState.available = pt_cp.vl["Motor_51"]["TSK_Status"] in (2, 3, 4, 5)
    ret.cruiseState.enabled = pt_cp.vl["Motor_51"]["TSK_Status"] in (3, 4, 5)
    ret.cruiseState.nonAdaptive = bool(pt_cp.vl["Motor_51"]["TSK_Limiter_ausgewaehlt"])

    tsk_faulted = pt_cp.vl["Motor_51"]["TSK_Status"] in (6, 7)
    engine_off = pt_cp.vl["Motor_54"]["Engine_On"] == 0
    long_control_inhibit = pt_cp.vl["VMM_02"]["Long_Control_Inhibit"] == 2
    ret.accFaulted = (self.update_acc_fault(tsk_faulted, engine_off, long_control_inhibit) or
                      ext_cp.vl["AWV_03"]["AWV_Unavailable"] == 1)  # AEB unavailable (i.e. radar covered)

    # TSK winds braking down through brake_only after driver brakes at low speeds. Requesting drive-off in this
    # state can fault TSK, and stock refuses to engage here as well, so block entry until it clears.
    # Secondly, after harshly braking, long control is temporarily inhibited (ignored as a fault above)
    ret.carNotReady = pt_cp.vl["Motor_51"]["TSK_Status"] == 5 or long_control_inhibit

    ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_stalk(240, pt_cp.vl["SMLS_01"]["BH_Blinker_li"],
                                                                            pt_cp.vl["SMLS_01"]["BH_Blinker_re"])

    if self.CP.flags & VolkswagenFlags.HAS_BSM:
      bsm_cp = pt_cp if self.CP.flags & VolkswagenFlags.MEB_GEN2 else ext_cp
      ret.leftBlindspot = (bool(bsm_cp.vl["MEB_Side_Assist_01"]["Blind_Spot_Info_Driver"]) or
                           bool(bsm_cp.vl["MEB_Side_Assist_01"]["Blind_Spot_Warn_Driver"]))
      ret.rightBlindspot = (bool(bsm_cp.vl["MEB_Side_Assist_01"]["Blind_Spot_Info_Passenger"]) or
                            bool(bsm_cp.vl["MEB_Side_Assist_01"]["Blind_Spot_Warn_Passenger"]))

    self.eps_stock_values = pt_cp.vl["LH_EPS_03"]
    self.ldw_stock_values = cam_cp.vl["LDW_02"] if self.CP.networkLocation == NetworkLocation.fwdCamera else {}
    self.gra_stock_values = pt_cp.vl["GRA_ACC_01"]
    self.klr_stock_values = pt_cp.vl["KLR_01"] if self.CP.flags & VolkswagenFlags.STOCK_KLR_PRESENT else {}

    ret.buttonEvents = self.create_button_events(pt_cp, self.CCP.BUTTONS)
    ret.lowSpeedAlert = self.update_low_speed_alert(ret.vEgo)

    self.frame += 1
    return ret

  def update_mlb(self, pt_cp, cam_cp, ext_cp, alt_cp) -> structs.CarState:
    ret = structs.CarState()

    self.parse_wheel_speeds(ret,
      pt_cp.vl["ESP_03"]["ESP_VL_Radgeschw"],
      pt_cp.vl["ESP_03"]["ESP_VR_Radgeschw"],
      pt_cp.vl["ESP_03"]["ESP_HL_Radgeschw"],
      pt_cp.vl["ESP_03"]["ESP_HR_Radgeschw"],
    )

    ret.gasPressed = pt_cp.vl["Motor_03"]["MO_Fahrpedalrohwert_01"] > 0
    ret.gearShifter = self.parse_gear_shifter(self.CCP.shifter_values.get(alt_cp.vl["Getriebe_03"]["GE_Waehlhebel"], None))

    # TODO: We don't have a true mainswitch state yet, might need stateful tracking on LS_01 if momentary-press is a thing
    # TSK_04.TSK_Status_GRA_ACC_02 0 = not engaged, 1 = engaged, 2 = engaged with driver accel override, 3 = fault
    ret.cruiseState.available = alt_cp.vl["TSK_04"]["TSK_Status_GRA_ACC_02"] in (0, 1, 2)
    ret.cruiseState.enabled = alt_cp.vl["TSK_04"]["TSK_Status_GRA_ACC_02"] in (1, 2)
    ret.accFaulted = alt_cp.vl["TSK_04"]["TSK_Status_GRA_ACC_02"] == 3
    ret.cruiseState.speed = ext_cp.vl["ACC_02"]["ACC_Wunschgeschw_02"] * CV.KPH_TO_MS

    self.parse_mlb_mqb_steering_state(ret, pt_cp)

    brake_pedal_pressed = bool(pt_cp.vl["Motor_03"]["MO_Fahrer_bremst"])
    brake_pressure_detected = bool(pt_cp.vl["ESP_05"]["ESP_Fahrer_bremst"])
    ret.brakePressed = brake_pedal_pressed or brake_pressure_detected
    ret.parkingBrake = bool(pt_cp.vl["Kombi_01"]["KBI_Handbremse"])
    ret.espDisabled = pt_cp.vl["ESP_01"]["ESP_Tastung_passiv"] != 0

    ret.leftBlinker = bool(pt_cp.vl["BCM"]["BLINKER_LEFT"])
    ret.rightBlinker = bool(pt_cp.vl["BCM"]["BLINKER_RIGHT"])

    ret.seatbeltUnlatched = bool(pt_cp.vl["Airbag_01"]["AB_Gurtwarn_VF"])
    ret.doorOpen = any([alt_cp.vl["Gateway_05"]["FT_Tuer_geoeffnet"],
                        alt_cp.vl["Gateway_05"]["BT_Tuer_geoeffnet"],
                        alt_cp.vl["Gateway_05"]["HL_Tuer_geoeffnet"],
                        alt_cp.vl["Gateway_05"]["HR_Tuer_geoeffnet"]])

    # Consume blind-spot monitoring info/warning LED states, if available.
    # Infostufe: BSM LED on, Warnung: BSM LED flashing
    if self.CP.flags & VolkswagenFlags.HAS_BSM:
      ret.leftBlindspot = bool(ext_cp.vl["SWA_01"]["SWA_Infostufe_SWA_li"]) or bool(ext_cp.vl["SWA_01"]["SWA_Warnung_SWA_li"])
      ret.rightBlindspot = bool(ext_cp.vl["SWA_01"]["SWA_Infostufe_SWA_re"]) or bool(ext_cp.vl["SWA_01"]["SWA_Warnung_SWA_re"])

    self.ldw_stock_values = cam_cp.vl["LDW_02"] if self.CP.networkLocation == NetworkLocation.fwdCamera else {}
    self.gra_stock_values = pt_cp.vl["LS_01"]

    ret.buttonEvents = self.create_button_events(pt_cp, self.CCP.BUTTONS)

    ret.cruiseState.standstill = self.CP.pcmCruise and self.esp_hold_confirmation
    ret.standstill = ret.vEgoRaw == 0

    self.frame += 1
    return ret

  def update_low_speed_alert(self, v_ego: float) -> bool:
    # Low speed steer alert hysteresis logic
    if (self.CP.minSteerSpeed - 1e-3) > CarControllerParams.DEFAULT_MIN_STEER_SPEED and v_ego < (self.CP.minSteerSpeed + 1.):
      self.low_speed_alert = True
    elif v_ego > (self.CP.minSteerSpeed + 2.):
      self.low_speed_alert = False
    return self.low_speed_alert

  def parse_mlb_mqb_steering_state(self, ret, pt_cp):
    ret.steeringAngleDeg = pt_cp.vl["LWI_01"]["LWI_Lenkradwinkel"] * (1, -1)[int(pt_cp.vl["LWI_01"]["LWI_VZ_Lenkradwinkel"])]
    ret.steeringRateDeg = pt_cp.vl["LWI_01"]["LWI_Lenkradw_Geschw"] * (1, -1)[int(pt_cp.vl["LWI_01"]["LWI_VZ_Lenkradw_Geschw"])]
    ret.steeringTorque = pt_cp.vl["LH_EPS_03"]["EPS_Lenkmoment"] * (1, -1)[int(pt_cp.vl["LH_EPS_03"]["EPS_VZ_Lenkmoment"])]
    ret.steeringPressed = abs(ret.steeringTorque) > self.CCP.STEER_DRIVER_ALLOWANCE

    in_drive = ret.gearShifter not in (GearShifter.park, GearShifter.reverse, GearShifter.neutral)
    hca_status = self.CCP.hca_status_values.get(pt_cp.vl["LH_EPS_03"]["EPS_HCA_Status"])
    ret.steerFaultTemporary, ret.steerFaultPermanent = self.update_hca_state(
      hca_status,
      in_drive=in_drive,
      steering_angle_deg=ret.steeringAngleDeg,
      steering_rate_deg=ret.steeringRateDeg,
      steering_pressed=ret.steeringPressed,
    )

  def update_hca_state(
    self,
    hca_status,
    in_drive: bool = True,
    steering_angle_deg: float = 0.0,
    steering_rate_deg: float = 0.0,
    steering_pressed: bool = False,
  ):
    # Treat FAULT as temporary during initial startup (<6s), permanent once EPS init completes.
    # DISABLED means the EPS hasn't been configured to support Lane Assist.
    # Transient REJECTED (4) / PREEMPTED (8) during high-angle (>85 deg), high-rate (>140 deg/s),
    # or driver-override steering is expected MQB EPS envelope behavior and must not fault/disconnect.
    self.eps_init_complete = self.eps_init_complete or (hca_status in ("DISABLED", "READY", "ACTIVE") or self.frame > 600)

    in_envelope_override = abs(steering_angle_deg) > 85.0 or abs(steering_rate_deg) > 140.0 or bool(steering_pressed)
    if in_envelope_override:
      self.hca_override_recovery_frames = 50  # 0.5s at 100Hz grace window for EPS 4/8 -> 3/5 transition
    elif self.hca_override_recovery_frames > 0:
      self.hca_override_recovery_frames -= 1

    suppress_transient_reject = in_envelope_override or (self.hca_override_recovery_frames > 0)

    perm_fault = bool(in_drive and (hca_status == "DISABLED" or (self.eps_init_complete and hca_status == "FAULT")))
    temp_fault = bool(
      (in_drive and hca_status in ("REJECTED", "PREEMPTED") and not suppress_transient_reject)
      or not self.eps_init_complete
    )
    return temp_fault, perm_fault

  def update_acc_fault(self, acc_fault, engine_off, long_inhibit, recovery_frames=10):
    # TSK temporarily faults when car is "off" (no power steering), and shortly after driver harshly brakes.
    # Both conditions rise with or slightly before TSK fault, and the fault trails the conditions clearing by under 100 ms
    if engine_off or long_inhibit:
      self.tsk_recovery_timer = self.frame
    return acc_fault and self.frame - self.tsk_recovery_timer >= recovery_frames

  @staticmethod
  def get_can_parsers(CP):
    if CP.flags & VolkswagenFlags.PQ:
      return CarState.get_can_parsers_pq(CP)
    elif CP.flags & VolkswagenFlags.MEB:
      return CarState.get_can_parsers_meb(CP)

    # manually configure optional, multi-bus, and variable-rate/edge-triggered messages
    pt_messages, cam_messages, alt_messages = [], [], []

    if not CP.flags & VolkswagenFlags.MLB:
      optional_multi_bus = [
        ("SWA_01", math.nan),
        ("ACC_10", math.nan),
        ("ACC_06", math.nan),
        ("ACC_02", math.nan),
      ]
      pt_messages += [
        ("Blinkmodi_02", 1),  # From J519 BCM (sent at 1Hz when no lights active, 50Hz when active)
        ("Kombi_03", math.nan),
      ] + optional_multi_bus
      cam_messages += [
        ("LDW_02", math.nan),
        ("Kombi_03", math.nan),
        ("HCA_01", 1 if CP.flags & VolkswagenFlags.STOCK_HCA_PRESENT else math.nan),
      ] + optional_multi_bus
      alt_messages += list(optional_multi_bus)
    elif CP.flags & VolkswagenFlags.STOCK_HCA_PRESENT:
      cam_messages += [
        ("HCA_01", 1),  # From R242 Driver assistance camera, 50Hz if steering/1Hz if not
      ]

    can_bus = CanBus(CP)
    return {
      Bus.pt: CANParser(DBC[CP.carFingerprint][Bus.pt], pt_messages, can_bus.pt),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], cam_messages, can_bus.cam),
      Bus.alt: CANParser(DBC[CP.carFingerprint][Bus.pt], alt_messages, can_bus.alt),
    }

  @staticmethod
  def get_can_parsers_pq(CP):
    return {
      Bus.pt: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus(CP).pt),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus(CP).cam),
      Bus.alt: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus(CP).alt),
    }

  @staticmethod
  def get_can_parsers_meb(CP):
    pt_messages = [
      # frequency changes too much for the CANParser to figure out
      ("Blinkmodi_02", 1),  # From J519 BCM (sent at 1Hz when no lights active, 50Hz when active)
      ("SMLS_01", 1),       # From Stalk Controls
    ]
    if CP.networkLocation == NetworkLocation.fwdCamera:
      pt_messages.append(("AWV_03", 1)) # Front Collision Detection (1 Hz when inactive, 50 Hz when active)

    cam_messages = []
    if CP.networkLocation == NetworkLocation.gateway:
      cam_messages.append(("AWV_03", 1)) # Front Collision Detection (1 Hz when inactive, 50 Hz when active)

    return {
      Bus.pt: CANParser(DBC[CP.carFingerprint][Bus.pt], pt_messages, CanBus(CP).pt),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], cam_messages, CanBus(CP).cam),
      Bus.alt: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus(CP).alt),
    }
