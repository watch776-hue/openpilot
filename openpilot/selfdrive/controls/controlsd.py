#!/usr/bin/env python3
import math
import threading
from numbers import Number

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, DT_CTRL, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog

from opendbc.car.car_helpers import interfaces
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.curve_speed import compute_curve_target_speed
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.longitudinal_planner import extract_model_curvatures
from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose

State = log.SelfdriveState.OpenpilotState
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
GearShifter = car.CarState.GearShifter
EventName = log.OnroadEvent.EventName

ACTUATOR_FIELDS = tuple(car.CarControl.Actuators.schema.fields.keys())
TIER3_GRA_MIN_SPEED_MS = 30.0 * CV.KPH_TO_MS

ALKA_DISENGAGE_EVENTS = frozenset({
  EventName.doorOpen,
  EventName.seatbeltNotLatched,
  EventName.reverseGear,
  EventName.wrongGear,
  EventName.wrongCarMode,
  EventName.parkBrake,
  EventName.espDisabled,
  EventName.canError,
  EventName.canBusMissing,
  EventName.controlsMismatch,
  EventName.relayMalfunction,
  EventName.cameraMalfunction,
  EventName.steerUnavailable,
  EventName.steerTempUnavailable,
  EventName.driverDistracted3,
  EventName.driverUnresponsive3,
  EventName.tooDistracted,
  EventName.excessiveActuation,
})


def _read_bool_param(params, key: str, default: bool) -> bool:
  if params is None:
    return default
  try:
    val = params.get(key, return_default=True)
  except Exception:
    return default
  if val is None:
    return default
  if isinstance(val, bool):
    return val
  if isinstance(val, bytes):
    val = val.decode(errors="ignore")
  return str(val).strip().lower() not in ("0", "false", "no", "off", "")


def _read_int_param(params, key: str, default: int, lo: int, hi: int) -> int:
  if params is None:
    return default
  try:
    val = params.get(key, return_default=True)
  except Exception:
    return default
  if val is None:
    return default
  if isinstance(val, bytes):
    val = val.decode(errors="ignore")
  try:
    return min(max(int(val), lo), hi)
  except (TypeError, ValueError):
    return default


def compute_alka_lat_active(CP, CS, always_on_lateral_enabled: bool, onroad_events=()) -> bool:
  """Always-On Lateral (ALKA / MADS, F12) eligibility check.

  Keeps lateral lane centering active whenever AlwaysOnLateral is enabled and
  CS.cruiseState.available (MQB TSK_Status in {2,3,4,5}) above minSteerSpeed,
  surviving manual brake/cancel presses while immediately disengaging on stalk
  main-off, reverse/park/neutral gear, door open, seatbelt unlatched, or faults.
  """
  if not always_on_lateral_enabled or CP.passive:
    return False
  if not CS.cruiseState.available:
    return False
  if CS.doorOpen or CS.seatbeltUnlatched:
    return False
  if CS.gearShifter in (GearShifter.reverse, GearShifter.park, GearShifter.neutral):
    return False
  if CS.parkingBrake or CS.espDisabled:
    return False
  if CS.steerFaultTemporary or CS.steerFaultPermanent:
    return False
  if any(
    getattr(e.name, "raw", e.name) in ALKA_DISENGAGE_EVENTS
    or getattr(e.name, "raw", e.name) == EventName.selfdriveInitializing
    or e.name == EventName.selfdriveInitializing
    or getattr(e, "immediateDisable", False)
    or getattr(e, "softDisable", False)
    for e in onroad_events
  ):
    return False
  standstill = abs(CS.vEgo) <= max(CP.minSteerSpeed, 0.3) or CS.standstill
  return bool(not standstill or CP.steerAtStandstill)


class Controls:
  def __init__(self) -> None:
    self.params = Params()
    cloudlog.info("controlsd is waiting for CarParams")
    self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("controlsd got CarParams")

    self.CI = interfaces[self.CP.carFingerprint](self.CP)

    self.sm = messaging.SubMaster(['lateralDelay', 'vehicleParameters', 'lateralTorqueParameters', 'modelV2', 'selfdriveState',
                                   'extrinsicsCalibration', 'deviceMotion', 'longitudinalPlan', 'lateralManeuverPlan', 'carState', 'carOutput',
                                   'driverMonitoringState', 'onroadEvents', 'driverAssistance'], poll='selfdriveState')
    self.pm = messaging.PubMaster(['carControl', 'controlsState'])

    self.steer_limited_by_safety = False
    self.curvature = 0.0
    self.desired_curvature = 0.0
    self._params_thread_running = False
    self._refresh_params()
    self.v_target_curve = math.inf

    self.pose_calibrator = PoseCalibrator()
    self.calibrated_pose: Pose | None = None

    self.LoC = LongControl(self.CP)
    self.VM = VehicleModel(self.CP)
    self.LaC: LatControl
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      self.LaC = LatControlAngle(self.CP, self.CI, DT_CTRL)
    elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      self.LaC = LatControlCurvature(self.CP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'pid':
      self.LaC = LatControlPID(self.CP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'torque':
      self.LaC = LatControlTorque(self.CP, self.CI, DT_CTRL)

  def _refresh_params(self) -> None:
    self.always_on_lateral_enabled = _read_bool_param(self.params, "AlwaysOnLateral", True)
    self.v_tsc_enabled = _read_bool_param(self.params, "VisionTurnSpeedControl", True)
    self.curve_profile = _read_int_param(self.params, "AudiQ3CurveProfile", 0, 0, 2)

  def update(self):
    self.sm.update(15)
    if self.sm.updated["extrinsicsCalibration"]:
      self.pose_calibrator.feed_extrinsics_calibration(self.sm['extrinsicsCalibration'])
    if self.sm.updated["deviceMotion"]:
      device_motion = Pose.from_device_motion(self.sm['deviceMotion'])
      self.calibrated_pose = self.pose_calibrator.build_calibrated_pose(device_motion)

  def state_control(self):
    CS = self.sm['carState']

    # Refresh persistent M3 control settings directly when not driven by run()'s background params_thread
    if not getattr(self, "_params_thread_running", False):
      self._refresh_params()

    # Update VehicleModel
    lp = self.sm['vehicleParameters']
    x = max(lp.stiffnessFactor, 0.1)
    sr = max(lp.steerRatio, 0.1)
    self.VM.update_params(x, sr)

    steer_angle_without_offset = math.radians(CS.steeringAngleDeg - lp.angleOffsetDeg)
    self.curvature = -self.VM.calc_curvature(steer_angle_without_offset, CS.vEgo, lp.roll)

    # Update Torque Params
    if self.CP.lateralTuning.which() == 'torque':
      torque_params = self.sm['lateralTorqueParameters']
      if self.sm.all_checks(['lateralTorqueParameters']) and torque_params.useParams:
        self.LaC.update_torque_parameters(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                           torque_params.frictionCoefficientFiltered)

    long_plan = self.sm['longitudinalPlan']
    model_v2 = self.sm['modelV2']

    # F11: Compute SUV vision curve target speed for Tier 3 GRA_ACC_01 compatibility
    if self.v_tsc_enabled:
      curvatures, speeds = extract_model_curvatures(model_v2)
      self.v_target_curve = compute_curve_target_speed(curvatures, speeds, CS.vEgo, roll=float(lp.roll), profile=self.curve_profile)
    else:
      self.v_target_curve = math.inf

    CC = car.CarControl.new_message()
    CC.enabled = self.sm['selfdriveState'].enabled

    # Check which actuators can be enabled (F12: AlwaysOnLateral keeps CC.latActive when cruise main available)
    standstill = abs(CS.vEgo) <= max(self.CP.minSteerSpeed, 0.3) or CS.standstill
    alka_lat_active = compute_alka_lat_active(self.CP, CS, self.always_on_lateral_enabled, self.sm['onroadEvents'])
    CC.latActive = (self.sm['selfdriveState'].active or alka_lat_active) and \
                   not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
                   (not standstill or self.CP.steerAtStandstill)
    CC.longActive = CC.enabled and not any(e.overrideLongitudinal for e in self.sm['onroadEvents']) and self.CP.openpilotLongitudinalControl

    actuators = CC.actuators
    actuators.longControlState = self.LoC.long_control_state

    # Enable blinkers while lane changing
    if model_v2.meta.laneChangeState != LaneChangeState.off:
      CC.leftBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.left
      CC.rightBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.right

    if not CC.latActive:
      self.LaC.reset()
    if not CC.longActive:
      self.LoC.reset()

    # accel PID loop
    pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, CS.vEgo, CS.vCruise * CV.KPH_TO_MS)
    actuators.accel = float(self.LoC.update(CC.longActive, CS, long_plan.aTarget, long_plan.shouldStop, pid_accel_limits))

    # Steering PID loop and lateral MPC
    # Reset desired curvature to current to avoid violating the limits on engage
    if self.sm.valid['lateralManeuverPlan']:
      new_desired_curvature = self.sm['lateralManeuverPlan'].desiredCurvature if CC.latActive else self.curvature
    else:
      new_desired_curvature = model_v2.action.desiredCurvature if CC.latActive else self.curvature
    self.desired_curvature, curvature_limited = clip_curvature(CS.vEgo, self.desired_curvature, new_desired_curvature, lp.roll)
    lat_delay = self.sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS

    actuators.curvature = self.desired_curvature
    steer, lateral_output, lac_log = self.LaC.update(CC.latActive, CS, self.VM, lp,
                                                     self.steer_limited_by_safety, self.desired_curvature,
                                                     curvature_limited, lat_delay)
    actuators.torque = float(steer)
    if self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      actuators.curvature = float(lateral_output)
    else:
      actuators.steeringAngleDeg = float(lateral_output)
    # Ensure no NaNs/Infs
    for p in ACTUATOR_FIELDS:
      attr = getattr(actuators, p)
      if not isinstance(attr, Number):
        continue

      if not math.isfinite(attr):
        cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
        setattr(actuators, p, 0.0)

    return CC, lac_log

  def publish(self, CC, lac_log):
    CS = self.sm['carState']

    # Orientation and angle rates can be useful for carcontroller
    # Only calibrated (car) frame is relevant for the carcontroller
    CC.currentCurvature = self.curvature
    if self.calibrated_pose is not None:
      CC.orientationNED = self.calibrated_pose.orientation.xyz.tolist()
      CC.angularVelocity = self.calibrated_pose.angular_velocity.xyz.tolist()

    CC.cruiseControl.override = CC.enabled and not CC.longActive and self.CP.openpilotLongitudinalControl
    CC.cruiseControl.cancel = CS.cruiseState.enabled and (not CC.enabled or not self.CP.pcmCruise)
    CC.cruiseControl.resume = CC.enabled and CS.cruiseState.standstill and not self.sm['longitudinalPlan'].shouldStop

    hudControl = CC.hudControl
    set_speed = float(CS.vCruiseCluster * CV.KPH_TO_MS)
    if self.CP.pcmCruise and self.v_tsc_enabled and math.isfinite(self.v_target_curve) and self.v_target_curve < set_speed:
      set_speed = min(set_speed, max(float(self.v_target_curve), TIER3_GRA_MIN_SPEED_MS))
    hudControl.setSpeed = set_speed
    hudControl.speedVisible = CC.enabled
    hudControl.lanesVisible = CC.enabled or CC.latActive
    hudControl.leadVisible = self.sm['longitudinalPlan'].hasLead
    hudControl.leadDistanceBars = self.sm['selfdriveState'].personality.raw + 1
    hudControl.visualAlert = self.sm['selfdriveState'].alertHudVisual

    hudControl.rightLaneVisible = True
    hudControl.leftLaneVisible = True
    if self.sm.valid['driverAssistance']:
      hudControl.leftLaneDepart = self.sm['driverAssistance'].leftLaneDeparture
      hudControl.rightLaneDepart = self.sm['driverAssistance'].rightLaneDeparture

    if self.sm['selfdriveState'].active or CC.latActive:
      CO = self.sm['carOutput']
      if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
        self.steer_limited_by_safety = abs(CC.actuators.steeringAngleDeg - CO.actuatorsOutput.steeringAngleDeg) > \
                                              STEER_ANGLE_SATURATION_THRESHOLD
      else:
        self.steer_limited_by_safety = abs(CC.actuators.torque - CO.actuatorsOutput.torque) > 1e-2

    # TODO: both controlsState and carControl valids should be set by
    #       sm.all_checks(), but this creates a circular dependency

    # controlsState
    dat = messaging.new_message('controlsState')
    dat.valid = CS.canValid
    cs = dat.controlsState

    cs.curvature = self.curvature
    cs.longitudinalPlanMonoTime = self.sm.logMonoTime['longitudinalPlan']
    cs.lateralPlanMonoTime = self.sm.logMonoTime['modelV2']
    cs.desiredCurvature = self.desired_curvature
    cs.longControlState = self.LoC.long_control_state
    cs.upAccelCmd = float(self.LoC.pid.p)
    cs.uiAccelCmd = float(self.LoC.pid.i)
    cs.ufAccelCmd = float(self.LoC.pid.f)
    cs.forceDecel = bool(self.sm['driverMonitoringState'].noResponseForceDecel or
                         (self.sm['selfdriveState'].state == State.softDisabling))

    # trigger the car's stock driver monitoring escalation
    CC.driverMonitoringEscalation = cs.forceDecel

    lat_tuning = self.CP.lateralTuning.which()
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      cs.lateralControlState.angleState = lac_log
    elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      cs.lateralControlState.curvatureState = lac_log
    elif lat_tuning == 'pid':
      cs.lateralControlState.pidState = lac_log
    elif lat_tuning == 'torque':
      cs.lateralControlState.torqueState = lac_log

    self.pm.send('controlsState', dat)

    # carControl
    cc_send = messaging.new_message('carControl')
    cc_send.valid = CS.canValid
    cc_send.carControl = CC
    self.pm.send('carControl', cc_send)

  def params_thread(self, evt: threading.Event) -> None:
    while not evt.is_set():
      self._refresh_params()
      evt.wait(0.1)

  def run(self):
    rk = Ratekeeper(100, print_delay_threshold=None)
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e,), daemon=True)
    self._params_thread_running = True
    try:
      t.start()
      while True:
        self.update()
        CC, lac_log = self.state_control()
        self.publish(CC, lac_log)
        rk.monitor_time()
    finally:
      self._params_thread_running = False
      e.set()
      t.join(timeout=1.0)


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  controls = Controls()
  controls.run()


if __name__ == "__main__":
  main()
