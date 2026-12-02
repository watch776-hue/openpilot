#!/usr/bin/env python3
import math
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.auto_overtake import AutoOvertakeController, evaluate_vision_lane_clearance, maneuver_inputs_ready
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed, compute_curve_target_speed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop, smooth_value
from openpilot.selfdrive.controls.lib.proactive_longitudinal import ProactiveLongitudinalController
from openpilot.selfdrive.controls.lib.turn_by_turn import TurnByTurnController
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
CURVE_DECEL_KP = 0.6
ACCEL_BOOST = {  # m/s^2
  log.LongitudinalPersonality.relaxed: 0.0,
  log.LongitudinalPersonality.standard: 0.05,
  log.LongitudinalPersonality.aggressive: 0.15,
}
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]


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


def extract_model_curvatures(model) -> tuple[list[float], list[float]]:
  """Extract predicted trajectory curvatures (1/m) and speeds (m/s) from modelV2."""
  try:
    vx_list = list(model.velocity.x)
    yr_list = list(model.orientationRate.z)
  except Exception:
    return [], []
  n = min(len(vx_list), len(yr_list))
  if n == 0:
    return [], []
  speeds = [max(float(vx_list[i]), 0.0) for i in range(n)]
  curvatures = [float(yr_list[i]) / max(speeds[i], 1.0) for i in range(n)]
  return curvatures, speeds


def extract_stop_distance(model, radar_state, v_ego: float, experimental_mode: bool, sm=None, explicit_stop_m: float | None = None) -> float | None:
  """Estimate distance to upcoming stop line / red light / stationary queue from vision & radar."""
  candidates: list[float] = []

  for raw_d in (explicit_stop_m,
                sm.get("stopDistanceM") if isinstance(sm, dict) else None,
                sm.get("stop_distance_m") if isinstance(sm, dict) else None):
    if raw_d is not None:
      try:
        d = float(raw_d)
        if math.isfinite(d) and d >= 0.0:
          candidates.append(d)
      except (TypeError, ValueError):
        pass

  if experimental_mode and v_ego > 1.5 and model is not None:
    try:
      xs = [float(x) for x in model.position.x]
      vs = [float(v) for v in model.velocity.x]
      ts = [float(t) for t in model.position.t]
      if len(xs) >= 2:
        if len(vs) == len(xs):
          if vs[-1] < 0.5:
            for i in range(len(xs)):
              if vs[i] < 0.5 and xs[i] >= 0.0:
                candidates.append(xs[i])
                break
          elif vs[-1] < 0.45 * v_ego and vs[-1] < vs[0] - 2.0 and xs[-1] > 1.0:
            a_tail = max((vs[0] ** 2 - vs[-1] ** 2) / (2.0 * max(xs[-1], 1.0)), 0.5)
            candidates.append(xs[-1] + (vs[-1] ** 2) / (2.0 * a_tail))
        elif len(vs) == 0:
          if len(ts) != len(xs):
            ts = list(ModelConstants.T_IDXS) if len(xs) == ModelConstants.IDX_N else list(np.linspace(0.0, 10.0, len(xs)))
          dt_end = max(ts[-1] - ts[-2], 0.05)
          v_end = (xs[-1] - xs[-2]) / dt_end
          if v_end < 0.5 and xs[-1] >= 0.0:
            candidates.append(xs[-1])
    except Exception:
      pass

    try:
      for lead in getattr(model, "leadsV3", ()):
        if float(lead.prob) > 0.5 and len(lead.x) > 0 and len(lead.v) > 0:
          y0 = abs(float(lead.y[0])) if len(lead.y) > 0 else 0.0
          if y0 < 1.5 and float(lead.v[0]) < 0.5 and float(lead.x[0]) > 1.0:
            candidates.append(float(lead.x[0]))
    except Exception:
      pass

  if radar_state is not None and v_ego > 1.5:
    try:
      lead_one = radar_state.leadOne
      if lead_one.present and float(lead_one.vLead) < 0.5 and float(lead_one.dRel) > 1.0:
        candidates.append(float(lead_one.dRel))
    except Exception:
      pass

  return min(candidates) if candidates else None


def extract_adjacent_targets(model, radar_state, v_ego: float, sm=None, explicit_targets=None,
                             lead_y_hist: dict[str, tuple[float, float]] | None = None,
                             dt: float = DT_MDL) -> list[dict[str, float]]:
  """Collect adjacent-lane vehicle tracks for F20 proactive cut-in anticipation."""
  targets: list[dict[str, float]] = []

  raw_extra = explicit_targets
  if raw_extra is None and isinstance(sm, dict):
    raw_extra = sm.get("adjacentTargets") or sm.get("adjacent_targets")
  if raw_extra:
    targets.extend(raw_extra)

  if radar_state is not None:
    try:
      for key, lead in (("leadOne", radar_state.leadOne), ("leadTwo", radar_state.leadTwo)):
        if lead.present and float(lead.dRel) > 0.5:
          y_now = float(lead.yRel)
          d_now = float(lead.dRel)
          v_lat = float(lead.deprecated.vLat) if hasattr(lead, "deprecated") else 0.0
          if lead_y_hist is not None:
            prev = lead_y_hist.get(key)
            if prev is not None and dt > 1e-3 and abs(d_now - prev[1]) < 8.0:
              v_lat_est = (y_now - prev[0]) / dt
              if abs(v_lat) < 1e-3 and abs(v_lat_est) < 10.0:
                v_lat = v_lat_est
            lead_y_hist[key] = (y_now, d_now)
          if 1.1 <= abs(y_now) <= 3.8:
            targets.append({
              "d_rel": d_now,
              "y_rel": y_now,
              "v_rel": float(lead.vRel),
              "v_y_rel": v_lat,
            })
        elif lead_y_hist is not None:
          lead_y_hist.pop(key, None)
    except Exception:
      pass

  if model is not None:
    try:
      for lead in getattr(model, "leadsV3", ()):
        if float(lead.prob) > 0.3 and len(lead.x) >= 1 and len(lead.y) >= 2:
          # radard.py convention: device-frame lead.y is right-positive; car-frame y_rel is left-positive
          y0 = -float(lead.y[0])
          if 1.1 <= abs(y0) <= 3.8 and float(lead.x[0]) > 0.5:
            dt_l = (float(lead.t[1]) - float(lead.t[0])) if len(lead.t) >= 2 else 2.0
            v_y = (-float(lead.y[1]) - y0) / max(dt_l, 0.1)
            v_rel = (float(lead.v[0]) - v_ego) if len(lead.v) >= 1 else 0.0
            targets.append({
              "d_rel": float(lead.x[0]),
              "y_rel": y0,
              "v_rel": v_rel,
              "v_y_rel": v_y,
            })
    except Exception:
      pass

  return targets


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt):
  target_accel = smooth_value(v_cruise - v_ego, a_cruise_prev, tau=1.0, dt=dt)
  target_accel = np.clip(target_accel, A_CRUISE_MIN, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner:
  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL, params=None):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    self.fcw = False
    self.dt = dt
    self.params = params
    if self.params is None:
      try:
        self.params = Params()
      except Exception:
        self.params = None

    self.curve_speed = CurveSpeed(dt)
    self.turn_by_turn = TurnByTurnController(dt=dt, params=self.params)
    self.proactive_long = ProactiveLongitudinalController(dt=dt, params=self.params)
    self.auto_overtake = AutoOvertakeController(dt=dt, params=self.params)

    self.experimental_mode = _read_bool_param(self.params, "ExperimentalMode", True)
    self.v_tsc_enabled = _read_bool_param(self.params, "VisionTurnSpeedControl", True)
    self.curve_profile = _read_int_param(self.params, "AudiQ3CurveProfile", 0, 0, 2)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False
    self.v_target_curve = float(V_CRUISE_MAX * CV.KPH_TO_MS)
    self.v_target_nav = float(V_CRUISE_MAX * CV.KPH_TO_MS)
    self.nav_plan = self.turn_by_turn.last_result
    self.proactive_result = None
    self.overtake_plan = self.auto_overtake.last_result
    self._lead_y_hist: dict[str, tuple[float, float]] = {}

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def _refresh_params(self) -> None:
    if self.params is None:
      return
    self.experimental_mode = _read_bool_param(self.params, "ExperimentalMode", True)
    self.v_tsc_enabled = _read_bool_param(self.params, "VisionTurnSpeedControl", True)
    self.curve_profile = _read_int_param(self.params, "AudiQ3CurveProfile", 0, 0, 2)

  def update(self, sm, adjacent_targets=None, stop_distance_m=None):
    self._refresh_params()

    CS = sm['carState']
    model = sm['modelV2']
    radar_state = sm['radarState']
    vp = sm['vehicleParameters']
    v_ego = CS.vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(CS.vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = CS.vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(CS.aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.curve_speed.reset()
      self.proactive_long.reset()
      self.auto_overtake.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or CS.standstill)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
    else:
      self.mpc.set_cur_state(v_ego, CS.aEgo)
    self.mpc.update(radar_state, personality=personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not CS.standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t = self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)

    # F11: SUV-tuned vision curve speed control
    roll = float(vp.roll)
    curve_offset = self.curve_speed.update(model, roll)
    curvatures, speeds = extract_model_curvatures(model)
    if self.v_tsc_enabled:
      self.v_target_curve = compute_curve_target_speed(curvatures, speeds, v_ego, roll=roll, profile=self.curve_profile)
    else:
      self.v_target_curve = float(V_CRUISE_MAX * CV.KPH_TO_MS)

    self.a_cruise = get_cruise_accel(v_cruise, v_ego, self.a_cruise, self.output_a_target, self.dt)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    candidates = [
      (output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
      (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop),
    ]

    if self.v_tsc_enabled and self.v_target_curve < v_ego:
      a_curve = float(np.clip((self.v_target_curve - v_ego) * CURVE_DECEL_KP, ACCEL_MIN, 0.0))
      candidates.append((a_curve, LongitudinalPlanSource.cruise, False))

    # F9: ExperimentalMode E2E red-light stop & trajectory longitudinal control
    if self.experimental_mode:
      output_a_target_e2e = model.action.desiredAcceleration + curve_offset
      speed_scale = np.interp(v_ego, [5.0, 10.0], [0.0, 1.0])
      accel_scale = np.interp(output_a_target_e2e, [-1.0, -0.5], [0.0, 1.0])
      output_a_target_e2e += ACCEL_BOOST[personality.raw] * speed_scale * accel_scale
      output_should_stop_e2e = bool(model.action.shouldStop)
      candidates.append((output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e))

    # F18: Turn-by-Turn predictive ramp/turn kinematic deceleration
    maneuver_ready = maneuver_inputs_ready(self.CP, CS)
    self.nav_plan = self.turn_by_turn.update(
      v_ego,
      maneuver_ready=maneuver_ready,
      left_blindspot=bool(CS.leftBlindspot),
      right_blindspot=bool(CS.rightBlindspot),
      steering_pressed=bool(CS.steeringPressed),
    )
    self.v_target_nav = float(self.nav_plan.v_target_nav)
    if self.nav_plan.a_target_nav < 0.0:
      candidates.append((self.nav_plan.a_target_nav, LongitudinalPlanSource.cruise, False))

    # F19: Highway Auto Overtake state & passing acceleration boost
    lead_one = radar_state.leadOne
    self.overtake_plan = self.auto_overtake.update(
      v_ego=v_ego,
      v_cruise=v_cruise,
      has_lead=bool(lead_one.present),
      v_lead=float(lead_one.vLead),
      d_lead=float(lead_one.dRel),
      left_blinker=bool(CS.leftBlinker),
      right_blinker=bool(CS.rightBlinker),
      left_blindspot=bool(CS.leftBlindspot),
      right_blindspot=bool(CS.rightBlindspot),
      left_lane_safe=evaluate_vision_lane_clearance(model, "left"),
      right_lane_safe=evaluate_vision_lane_clearance(model, "right"),
      lateral_active=not reset_state and maneuver_ready,
      steering_pressed=bool(CS.steeringPressed),
      brake_pressed=bool(CS.brakePressed),
    )

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.output_should_stop = any(s for _, _, s in candidates)

    # F20: Proactive cut-in anticipation & early smooth red-light / stationary queue deceleration
    if reset_state:
      self._lead_y_hist.clear()
    resolved_adjacent = extract_adjacent_targets(
      model, radar_state, v_ego, sm=sm, explicit_targets=adjacent_targets,
      lead_y_hist=self._lead_y_hist, dt=self.dt,
    )
    resolved_stop_m = extract_stop_distance(model, radar_state, v_ego, self.experimental_mode, sm=sm, explicit_stop_m=stop_distance_m)
    self.proactive_result = self.proactive_long.update(
      v_ego,
      output_a_target,
      adjacent_targets=resolved_adjacent,
      stop_distance_m=resolved_stop_m,
    )
    output_a_target = min(output_a_target, self.proactive_result.a_target, self.proactive_result.a_max_clamp)

    # Apply F19 overtake passing boost only when actively executing a lane change and clear of braking/proactive/stop constraints
    lane_changing = model.meta.laneChangeState in (
      log.LaneChangeState.laneChangeStarting,
      log.LaneChangeState.laneChangeFinishing,
    )
    mpc_source_raw = getattr(self.mpc.source, "raw", self.mpc.source)
    lead_constrained = mpc_source_raw in (
      LongitudinalPlanSource.lead0,
      LongitudinalPlanSource.lead1,
      LongitudinalPlanSource.lead2,
    )
    if (lane_changing
        and self.overtake_plan.state == "executing"
        and self.overtake_plan.overtake_accel_boost > 0.0
        and output_a_target >= 0.0
        and self.nav_plan.a_target_nav >= 0.0
        and (not self.v_tsc_enabled or self.v_target_curve >= v_ego)
        and not lead_constrained
        and not self.proactive_result.cut_in_detected
        and not self.proactive_result.early_stop_active
        and not self.output_should_stop):
      output_a_target = min(output_a_target + self.overtake_plan.overtake_accel_boost,
                            self.proactive_result.a_max_clamp, ACCEL_MAX)

    self.output_a_target = float(np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX))

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)
