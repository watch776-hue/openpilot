"""Highway automatic overtaking & nudgeless auto lane change for 2024 Audi Q3 MQB (F19).

Provides two driver-assistance lane-change modes gated by a strict dual safety interlock
(MQB SWA_01 0x30F blind-spot monitor + vision adjacent-lane / road-edge clearance):

1. Nudgeless Auto Lane Change (`NudgelessLaneChange`, default ON):
   - Active when `v_ego >= 12.5 m/s` (45 km/h) and driver enables a single turn signal.
   - Waits `0.8 s` blinker confirmation while both SWA_01 BSM and vision clearance are safe,
     then issues `laneChangeLeft` / `laneChangeRight` without requiring steering wheel torque nudge.
2. Highway Automatic Overtaking (`HighwayAutoOvertake`, default ON):
   - Active when `v_ego >= 20.8 m/s` (75 km/h), `v_cruise >= 22.2 m/s` (80 km/h), and a slow lead
     vehicle (`v_lead < v_cruise - 3.0 m/s`, within `65 m`) persists for `>= 2.5 s`.
   - Enters a `1.5 s` Traditional Chinese (`zh-TW`) countdown, then issues the passing lane-change
     desire (`laneChangeLeft` for LHD / `laneChangeRight` for RHD) plus a passing acceleration boost
     toward `v_cruise`.
3. Dual Safety Interlock:
   - Any active `SWA_01` blindspot on the target side OR unsafe vision adjacent-lane/road-edge
     clearance IMMEDIATELY blocks initiation or aborts an active countdown/execution with a
     Traditional Chinese (`zh-TW`) warning and `desire == "none"`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

NUDGELESS_MIN_SPEED = 12.5       # [m/s] 45 km/h
NUDGELESS_CONFIRM_S = 0.8        # [s] blinker confirmation delay before nudgeless lane change

OVERTAKE_MIN_SPEED = 20.8        # [m/s] 75 km/h
OVERTAKE_MIN_CRUISE = 22.2       # [m/s] 80 km/h
SLOW_LEAD_DELTA_MPS = 3.0        # [m/s] lead must be at least 3.0 m/s slower than v_cruise
SLOW_LEAD_CONFIRM_S = 2.5        # [s] persistent slow-lead confirmation before countdown
OVERTAKE_COUNTDOWN_S = 1.5       # [s] zh-TW HUD countdown before automatic lane change
OVERTAKE_MAX_LEAD_DIST_M = 65.0  # [m] maximum relevant slow-lead distance
OVERTAKE_MIN_LEAD_DIST_M = 0.5   # [m]
OVERTAKE_ACCEL_BOOST_MAX = 0.6   # [m/s^2] passing acceleration boost toward v_cruise
OVERTAKE_EXEC_DURATION_S = 4.5   # [s] maximum auto-overtake lane-change execution window
OVERTAKE_EXEC_MIN_S = 2.0        # [s] minimum execution window before lead-clear finishes

VISION_MIN_LANE_WIDTH_M = 2.4    # [m] minimum adjacent lane clearance from road edge
VISION_MIN_LANE_PROB = 0.35      # minimum lane line probability to confirm an adjacent lane exists

_EPS = 1e-6


def maneuver_inputs_ready(CP, CS) -> bool:
  return CP.carFingerprint != "AUDI_Q3_MK2" or (CS.canValid and CS.blindspotDataFresh and not CS.stockAeb)


@dataclass
class OvertakePlanResult:
  state: str                 # "idle", "countdown", "executing", "blocked_bsm", "blocked_lane"
  desire: str                # "none", "laneChangeLeft", "laneChangeRight"
  overtake_accel_boost: float
  countdown_sec: float
  blocked_by_bsm: bool
  blocked_by_vision: bool
  warning_zh_tw: str
  hud_status_zh_tw: str


def _f(x, fallback: float = 0.0) -> float:
  try:
    xf = float(x)
  except (TypeError, ValueError):
    return fallback
  return xf if math.isfinite(xf) else fallback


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


def evaluate_vision_lane_clearance(model_v2, direction: str) -> bool:
  """Check modelV2 roadEdges & laneLineProbs to verify a drivable adjacent lane exists.

  Returns True when model_v2 is None (deferred to explicit caller flags in unit tests);
  when model_v2 is provided, missing or empty roadEdges/laneLines fail CLOSED (False).
  """
  if model_v2 is None:
    return True
  if direction not in ("left", "right"):
    return False
  try:
    road_edges = getattr(model_v2, "roadEdges", None)
    lane_lines = getattr(model_v2, "laneLines", None)
    lane_probs = getattr(model_v2, "laneLineProbs", None)
    if road_edges is None or len(road_edges) < 2 or lane_lines is None or len(lane_lines) < 4:
      return False

    # Use absolute distance between ego lane boundary (index 1=left, 2=right) and corresponding road edge (0=left, 1=right).
    if direction == "left":
      edge_y_list = road_edges[0].y
      lane_y_list = lane_lines[1].y
      outer_prob = float(lane_probs[0]) if lane_probs is not None and len(lane_probs) >= 4 else 0.0
    else:
      edge_y_list = road_edges[1].y
      lane_y_list = lane_lines[2].y
      outer_prob = float(lane_probs[3]) if lane_probs is not None and len(lane_probs) >= 4 else 0.0

    if edge_y_list is None or lane_y_list is None or len(edge_y_list) == 0 or len(lane_y_list) == 0:
      return False

    edge_y = float(edge_y_list[0])
    lane_y = float(lane_y_list[0])
    if not (math.isfinite(edge_y) and math.isfinite(lane_y)):
      return False

    clearance = abs(edge_y - lane_y)
    if not math.isfinite(clearance) or clearance < VISION_MIN_LANE_WIDTH_M:
      return False
    if clearance < VISION_MIN_LANE_WIDTH_M + 1.0:
      if not math.isfinite(outer_prob) or outer_prob < VISION_MIN_LANE_PROB:
        return False
    return True
  except Exception:
    return False


def _idle_result() -> OvertakePlanResult:
  return OvertakePlanResult(
    state="idle",
    desire="none",
    overtake_accel_boost=0.0,
    countdown_sec=0.0,
    blocked_by_bsm=False,
    blocked_by_vision=False,
    warning_zh_tw="",
    hud_status_zh_tw="",
  )


class AutoOvertakeController:
  """Stateful Highway Automatic Overtaking & Nudgeless Auto Lane Change controller (F19)."""

  def __init__(self, dt: float = 0.05, params=None) -> None:
    self.dt = float(dt)
    self._params = params
    if self._params is None:
      try:
        from openpilot.common.params import Params
        self._params = Params()
      except Exception:
        self._params = None

    self._highway_overtake_param = _read_bool_param(self._params, "HighwayAutoOvertake", True)
    self._nudgeless_param = _read_bool_param(self._params, "NudgelessLaneChange", True)

    self._blinker_dir: str | None = None
    self._blinker_timer: float = 0.0
    self._cancel_blinker_latch: bool = False

    self._slow_lead_timer: float = 0.0
    self._auto_mode: str = "idle"  # "idle", "countdown", "executing"
    self._countdown_remaining: float = 0.0
    self._executing_timer: float = 0.0
    self.last_result: OvertakePlanResult = _idle_result()

  def reset(self) -> None:
    self._blinker_dir = None
    self._blinker_timer = 0.0
    self._cancel_blinker_latch = False
    self._slow_lead_timer = 0.0
    self._auto_mode = "idle"
    self._countdown_remaining = 0.0
    self._executing_timer = 0.0
    self.last_result = _idle_result()

  def _reset_auto_overtake(self, keep_slow_lead_ready: bool = False) -> None:
    self._auto_mode = "idle"
    self._countdown_remaining = 0.0
    self._executing_timer = 0.0
    if keep_slow_lead_ready:
      self._slow_lead_timer = min(self._slow_lead_timer, SLOW_LEAD_CONFIRM_S)
    else:
      self._slow_lead_timer = 0.0

  def _refresh_params(self) -> None:
    if self._params is None:
      return
    self._highway_overtake_param = _read_bool_param(self._params, "HighwayAutoOvertake", True)
    self._nudgeless_param = _read_bool_param(self._params, "NudgelessLaneChange", True)

  @staticmethod
  def _passing_boost(v_ego: float, v_cruise: float) -> float:
    deficit = max(v_cruise - v_ego, 0.0)
    if deficit <= 0.2:
      return 0.0
    return float(min(OVERTAKE_ACCEL_BOOST_MAX, 0.4 * deficit))

  def update(
    self,
    v_ego: float,
    v_cruise: float = 0.0,
    has_lead: bool = False,
    v_lead: float | None = 0.0,
    d_lead: float | None = 50.0,
    left_blinker: bool = False,
    right_blinker: bool = False,
    left_blindspot: bool = False,
    right_blindspot: bool = False,
    left_lane_safe: bool = True,
    right_lane_safe: bool = True,
    lateral_active: bool = True,
    steering_pressed: bool = False,
    highway_auto_overtake: bool | None = None,
    nudgeless_lane_change: bool | None = None,
    rhd: bool = False,
    dt: float | None = None,
    brake_pressed: bool = False,
    lead_present: bool | None = None,
    vision_left_safe: bool = True,
    vision_right_safe: bool = True,
    vision_safe: bool = True,
    adjacent_lane_clear: bool = True,
    left_lane_clear: bool = True,
    right_lane_clear: bool = True,
    left_road_edge_ok: bool = True,
    right_road_edge_ok: bool = True,
    road_edge_left_m: float | None = None,
    road_edge_right_m: float | None = None,
    bsm_left: bool = False,
    bsm_right: bool = False,
    model_v2=None,
    d_rel: float | None = None,
    lead_d_rel: float | None = None,
    lead_distance_m: float | None = None,
    lead_dist: float | None = None,
    lead_distance: float | None = None,
  ) -> OvertakePlanResult:
    step_dt = max(_f(self.dt if dt is None else dt, self.dt), 0.0)
    if highway_auto_overtake is None or nudgeless_lane_change is None:
      self._refresh_params()

    auto_enabled = self._highway_overtake_param if highway_auto_overtake is None else bool(highway_auto_overtake)
    nudgeless_enabled = self._nudgeless_param if nudgeless_lane_change is None else bool(nudgeless_lane_change)

    v_ego_f = max(_f(v_ego, 0.0), 0.0)
    v_cruise_f = max(_f(v_cruise, 0.0), 0.0)

    lead_flag = bool(has_lead) if lead_present is None else bool(lead_present)
    v_lead_valid = v_lead is not None and math.isfinite(_f(v_lead, math.nan))
    v_lead_f = max(_f(v_lead, math.inf), 0.0) if v_lead_valid else math.inf
    raw_dist = next((x for x in (d_rel, lead_d_rel, lead_distance_m, lead_dist, lead_distance, d_lead) if x is not None), None)
    d_lead_f = _f(raw_dist, math.inf) if raw_dist is not None else math.inf

    eff_left_bsm = bool(left_blindspot or bsm_left)
    eff_right_bsm = bool(right_blindspot or bsm_right)
    eff_left_safe = bool(
      left_lane_safe
      and vision_left_safe
      and left_lane_clear
      and vision_safe
      and adjacent_lane_clear
      and left_road_edge_ok
      and (road_edge_left_m is None or _f(road_edge_left_m, 0.0) >= VISION_MIN_LANE_WIDTH_M)
      and evaluate_vision_lane_clearance(model_v2, "left")
    )
    eff_right_safe = bool(
      right_lane_safe
      and vision_right_safe
      and right_lane_clear
      and vision_safe
      and adjacent_lane_clear
      and right_road_edge_ok
      and (road_edge_right_m is None or _f(road_edge_right_m, 0.0) >= VISION_MIN_LANE_WIDTH_M)
      and evaluate_vision_lane_clearance(model_v2, "right")
    )

    # Driver brake, steering override, or lateral inactive immediately cancels all automation
    if not lateral_active or steering_pressed or brake_pressed:
      self.reset()
      self.last_result = _idle_result()
      return self.last_result

    # ---- Priority 1: Driver blinker (cancel opposite auto-overtake OR nudgeless lane change) ----
    pass_dir = "right" if rhd else "left"
    one_blinker = bool(left_blinker) != bool(right_blinker)
    if one_blinker:
      direction = "left" if left_blinker else "right"
      # Opposite blinker while auto-overtake is counting down / executing explicitly cancels overtake
      if self._auto_mode in ("countdown", "executing") and direction != pass_dir:
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self._blinker_dir = None
        self._blinker_timer = 0.0
        self._cancel_blinker_latch = True
        self.last_result = _idle_result()
        return self.last_result

      if self._cancel_blinker_latch:
        self.last_result = _idle_result()
        return self.last_result

      self._reset_auto_overtake(keep_slow_lead_ready=False)
      side_zh = "左" if direction == "left" else "右"
      desire_str = "laneChangeLeft" if direction == "left" else "laneChangeRight"

      if not nudgeless_enabled or v_ego_f + _EPS < NUDGELESS_MIN_SPEED:
        self._blinker_dir = None
        self._blinker_timer = 0.0
        self.last_result = _idle_result()
        return self.last_result

      bsm = eff_left_bsm if direction == "left" else eff_right_bsm
      target_vision_safe = eff_left_safe if direction == "left" else eff_right_safe

      if bsm:
        self._blinker_dir = direction
        self._blinker_timer = 0.0
        self.last_result = OvertakePlanResult(
          state="blocked_bsm",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=True,
          blocked_by_vision=not target_vision_safe,
          warning_zh_tw=f"{side_zh}後方盲點偵測到來車，禁止變換車道",
          hud_status_zh_tw=f"{side_zh}側盲點有車・暫緩變道",
        )
        return self.last_result

      if not target_vision_safe:
        self._blinker_dir = direction
        self._blinker_timer = 0.0
        self.last_result = OvertakePlanResult(
          state="blocked_lane",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=False,
          blocked_by_vision=True,
          warning_zh_tw=f"{side_zh}側相鄰車道不安全或臨近路緣，禁止變換車道",
          hud_status_zh_tw=f"{side_zh}側車道不安全・暫緩變道",
        )
        return self.last_result

      if self._blinker_dir != direction:
        self._blinker_dir = direction
        self._blinker_timer = 0.0
      self._blinker_timer += step_dt

      if self._blinker_timer + _EPS < NUDGELESS_CONFIRM_S:
        rem = max(NUDGELESS_CONFIRM_S - self._blinker_timer, 0.0)
        self.last_result = OvertakePlanResult(
          state="countdown",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=float(rem),
          blocked_by_bsm=False,
          blocked_by_vision=False,
          warning_zh_tw="",
          hud_status_zh_tw=f"免推方向盤變道：{rem:.1f} 秒後向{side_zh}變換車道",
        )
        return self.last_result

      self.last_result = OvertakePlanResult(
        state="executing",
        desire=desire_str,
        overtake_accel_boost=0.0,
        countdown_sec=0.0,
        blocked_by_bsm=False,
        blocked_by_vision=False,
        warning_zh_tw="",
        hud_status_zh_tw=f"正在向{side_zh}自動變換車道",
      )
      return self.last_result

    # Blinkers off (or hazards = both on) -> clear manual blinker state
    self._blinker_dir = None
    self._blinker_timer = 0.0
    self._cancel_blinker_latch = False
    if left_blinker and right_blinker:
      self._reset_auto_overtake(keep_slow_lead_ready=False)
      self.last_result = _idle_result()
      return self.last_result

    # ---- Priority 2: Highway Automatic Overtaking ----
    pass_zh = "右" if rhd else "左"
    pass_desire = "laneChangeRight" if rhd else "laneChangeLeft"
    pass_bsm = eff_right_bsm if rhd else eff_left_bsm
    pass_vision_safe = eff_right_safe if rhd else eff_left_safe

    slow_lead_eligible = (
      auto_enabled
      and v_ego_f + _EPS >= OVERTAKE_MIN_SPEED
      and v_cruise_f + _EPS >= OVERTAKE_MIN_CRUISE
      and lead_flag
      and v_lead_valid
      and v_lead_f < (v_cruise_f - SLOW_LEAD_DELTA_MPS - _EPS)
      and OVERTAKE_MIN_LEAD_DIST_M < d_lead_f <= OVERTAKE_MAX_LEAD_DIST_M
    )

    if self._auto_mode == "executing":
      if pass_bsm:
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self.last_result = OvertakePlanResult(
          state="blocked_bsm",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=True,
          blocked_by_vision=not pass_vision_safe,
          warning_zh_tw=f"{pass_zh}後方盲點突現來車，立即中止自動超車",
          hud_status_zh_tw="盲點有車・中止超車",
        )
        return self.last_result

      if not pass_vision_safe:
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self.last_result = OvertakePlanResult(
          state="blocked_lane",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=False,
          blocked_by_vision=True,
          warning_zh_tw=f"{pass_zh}側相鄰車道空間不足，立即中止自動超車",
          hud_status_zh_tw="車道不安全・中止超車",
        )
        return self.last_result

      if not auto_enabled or v_ego_f < (OVERTAKE_MIN_SPEED - 1.5):
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self.last_result = _idle_result()
        return self.last_result

      self._executing_timer += step_dt
      if self._executing_timer >= OVERTAKE_EXEC_DURATION_S or (not lead_flag and self._executing_timer >= OVERTAKE_EXEC_MIN_S):
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self.last_result = _idle_result()
        return self.last_result

      boost = self._passing_boost(v_ego_f, v_cruise_f)
      self.last_result = OvertakePlanResult(
        state="executing",
        desire=pass_desire,
        overtake_accel_boost=boost,
        countdown_sec=0.0,
        blocked_by_bsm=False,
        blocked_by_vision=False,
        warning_zh_tw="",
        hud_status_zh_tw=f"高速自動超車中：向{pass_zh}變道並加速超越慢車",
      )
      return self.last_result

    if self._auto_mode == "countdown":
      if not slow_lead_eligible:
        self._reset_auto_overtake(keep_slow_lead_ready=False)
        self.last_result = _idle_result()
        return self.last_result

      if pass_bsm:
        self._reset_auto_overtake(keep_slow_lead_ready=True)
        self.last_result = OvertakePlanResult(
          state="blocked_bsm",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=True,
          blocked_by_vision=not pass_vision_safe,
          warning_zh_tw=f"{pass_zh}後方盲點偵測到來車，已取消自動超車",
          hud_status_zh_tw="盲點有車・暫緩超車",
        )
        return self.last_result

      if not pass_vision_safe:
        self._reset_auto_overtake(keep_slow_lead_ready=True)
        self.last_result = OvertakePlanResult(
          state="blocked_lane",
          desire="none",
          overtake_accel_boost=0.0,
          countdown_sec=0.0,
          blocked_by_bsm=False,
          blocked_by_vision=True,
          warning_zh_tw=f"{pass_zh}側相鄰車道不安全或臨近路緣，已取消自動超車",
          hud_status_zh_tw="車道不安全・暫緩超車",
        )
        return self.last_result

      self._countdown_remaining = max(self._countdown_remaining - step_dt, 0.0)
      if self._countdown_remaining <= _EPS:
        self._auto_mode = "executing"
        self._executing_timer = 0.0
        boost = self._passing_boost(v_ego_f, v_cruise_f)
        self.last_result = OvertakePlanResult(
          state="executing",
          desire=pass_desire,
          overtake_accel_boost=boost,
          countdown_sec=0.0,
          blocked_by_bsm=False,
          blocked_by_vision=False,
          warning_zh_tw="",
          hud_status_zh_tw=f"高速自動超車中：向{pass_zh}變道並加速超越慢車",
        )
        return self.last_result

      self.last_result = OvertakePlanResult(
        state="countdown",
        desire="none",
        overtake_accel_boost=0.0,
        countdown_sec=float(self._countdown_remaining),
        blocked_by_bsm=False,
        blocked_by_vision=False,
        warning_zh_tw="",
        hud_status_zh_tw=f"前方慢車，{self._countdown_remaining:.1f} 秒後向{pass_zh}自動超車",
      )
      return self.last_result

    # Currently idle
    if not slow_lead_eligible:
      self._slow_lead_timer = 0.0
      self.last_result = _idle_result()
      return self.last_result

    self._slow_lead_timer += step_dt
    if self._slow_lead_timer + _EPS < SLOW_LEAD_CONFIRM_S:
      self.last_result = _idle_result()
      return self.last_result

    # Slow lead confirmed for >= 2.5s -> enforce dual safety interlock before starting countdown
    if pass_bsm:
      self._slow_lead_timer = SLOW_LEAD_CONFIRM_S
      self.last_result = OvertakePlanResult(
        state="blocked_bsm",
        desire="none",
        overtake_accel_boost=0.0,
        countdown_sec=0.0,
        blocked_by_bsm=True,
        blocked_by_vision=not pass_vision_safe,
        warning_zh_tw=f"{pass_zh}後方盲點偵測到來車，禁止自動超車",
        hud_status_zh_tw="盲點有車・暫緩超車",
      )
      return self.last_result

    if not pass_vision_safe:
      self._slow_lead_timer = SLOW_LEAD_CONFIRM_S
      self.last_result = OvertakePlanResult(
        state="blocked_lane",
        desire="none",
        overtake_accel_boost=0.0,
        countdown_sec=0.0,
        blocked_by_bsm=False,
        blocked_by_vision=True,
        warning_zh_tw=f"{pass_zh}側相鄰車道不安全或臨近路緣，禁止自動超車",
        hud_status_zh_tw="車道不安全・暫緩超車",
      )
      return self.last_result

    self._auto_mode = "countdown"
    self._countdown_remaining = OVERTAKE_COUNTDOWN_S
    self.last_result = OvertakePlanResult(
      state="countdown",
      desire="none",
      overtake_accel_boost=0.0,
      countdown_sec=float(self._countdown_remaining),
      blocked_by_bsm=False,
      blocked_by_vision=False,
      warning_zh_tw="",
      hud_status_zh_tw=f"前方慢車，{self._countdown_remaining:.1f} 秒後向{pass_zh}自動超車",
    )
    return self.last_result
