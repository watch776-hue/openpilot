"""Turn-by-Turn navigation assistance ("Navigate on openpilot") for the 2024 Audi Q3 MQB (F18).

Consumes a single upcoming maneuver (Param `NavManeuverJson`):
  {"maneuver_type": "exit_right"|"exit_left"|"turn_right"|"turn_left"|
                    "lane_change_right"|"lane_change_left"|"straight",
   "distance_m": float, "target_speed_mps": float | null, "road_name": str}

and produces
  * a kinematic speed plan toward the maneuver (comfort profile a_comfort = 1.6 m/s^2): the speed
    still allowed now is v_target_nav = sqrt(v_man^2 + 2 * a_comfort * d) and the deceleration
    needed to reach v_man at the maneuver point is (v_man^2 - v_ego^2) / (2 * d);
  * an SWA_01 (0x30F) blind-spot gated model `Desire` (laneChangeLeft/Right, turnLeft/Right);
  * a torque-boundary advisory on tight urban 90 deg turns where the MQB EPS HCA envelope
    (3.00 Nm / ~105 deg steering angle, see F16) may be exceeded and the driver must assist;
  * a Traditional Chinese (zh-TW) HUD string.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

A_COMFORT = 1.6                 # [m/s^2] comfort deceleration defining v_target_nav
A_ONSET = 0.5                   # [m/s^2] begin braking once the required deceleration reaches this
A_NAV_MAX_DECEL = 3.0           # [m/s^2] nav never requests more than this (planner/AEB own harder braking)
NAV_NO_LIMIT_SPEED = 70.0       # [m/s] reported v_target_nav when no maneuver constrains speed
MAX_SPEED_MPS = 200.0           # [m/s] upper bound before squaring to prevent OverflowError
MAX_DIST_M = 1e9                # [m] upper bound on distance_m to prevent float overflow
MIN_DIST = 1.0                  # [m] singularity guard for kinematic division

DEFAULT_EXIT_SPEED = 13.9       # [m/s] 50 km/h ramp speed
DEFAULT_TURN_SPEED = 5.5        # [m/s] 20 km/h urban 90 deg turn speed

TURN_DESIRE_DIST = 30.0         # [m] turn desire is requested inside this distance
EXIT_DESIRE_DIST = 100.0        # [m] ramp (exit-side lane change) desire inside this distance
LANE_CHANGE_MIN_WINDOW = 300.0  # [m] nav lane change requested inside max(300 m, 12 s of travel)
LANE_CHANGE_WINDOW_TIME = 12.0
PASSED_MANEUVER_DIST = -30.0    # [m] maneuvers further behind than this are considered complete

MQB_EPS_TORQUE_LIMIT_NM = 3.00
MQB_HCA_ANGLE_LIMIT_DEG = 105.0

MANEUVER_TYPES = ("exit_right", "exit_left", "turn_right", "turn_left", "lane_change_right", "lane_change_left", "straight")

_ZH_ACTION = {
  "exit_right": "右側出口",
  "exit_left": "左側出口",
  "turn_right": "右轉",
  "turn_left": "左轉",
  "lane_change_right": "向右變換車道",
  "lane_change_left": "向左變換車道",
  "straight": "直行",
}


@dataclass
class NavPlanResult:
  v_target_nav: float
  a_target_nav: float
  desire: str
  lane_change_blocked_by_bsm: bool
  hud_text_zh_tw: str
  torque_boundary_advisory: bool


def _f(x, fallback: float) -> float:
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


def parse_maneuver(maneuver: Mapping[str, Any] | str | bytes | None) -> dict[str, Any] | None:
  """Normalize a maneuver dict / JSON string. Returns None for empty, malformed or unknown maneuvers."""
  if maneuver is None:
    return None
  if isinstance(maneuver, bytes):
    maneuver = maneuver.decode("utf-8", errors="ignore")
  if isinstance(maneuver, str):
    if not maneuver.strip():
      return None
    try:
      maneuver = json.loads(maneuver)
    except (ValueError, TypeError):
      return None
  if not isinstance(maneuver, Mapping):
    return None
  m_type = maneuver.get("maneuver_type")
  if m_type not in MANEUVER_TYPES:
    return None
  dist = _f(maneuver.get("distance_m"), math.nan)
  if math.isnan(dist):
    return None
  ts = maneuver.get("target_speed_mps")
  target = _f(ts, math.nan) if ts is not None else math.nan
  return {
    "maneuver_type": m_type,
    "distance_m": dist,
    "target_speed_mps": None if math.isnan(target) or target < 0.0 else target,
    "road_name": str(maneuver.get("road_name") or ""),
  }


def maneuver_from_nav_instruction(nav_instruction: Any) -> dict[str, Any] | None:
  """Convert a cereal log.NavInstruction (from openpilot navd.py) into a normalized maneuver dict."""
  if nav_instruction is None:
    return None
  raw_type = str(getattr(nav_instruction, "maneuverType", "") or "").strip().lower()
  raw_mod = str(getattr(nav_instruction, "maneuverModifier", "") or "").strip().lower()
  dist = _f(getattr(nav_instruction, "maneuverDistance", math.nan), math.nan)
  if math.isnan(dist):
    return None
  if not raw_type and not raw_mod:
    return None

  has_left = "left" in raw_mod
  has_right = "right" in raw_mod

  if raw_type in ("off ramp", "on ramp", "fork"):
    if has_left:
      m_type = "exit_left"
    elif has_right:
      m_type = "exit_right"
    else:
      m_type = "straight"
  elif raw_type in ("turn", "end of road", "roundabout", "rotary", "exit roundabout", "exit rotary", "new name"):
    if has_left:
      m_type = "turn_left"
    elif has_right:
      m_type = "turn_right"
    else:
      m_type = "straight"
  elif raw_type in ("merge", "continue"):
    if has_left:
      m_type = "lane_change_left"
    elif has_right:
      m_type = "lane_change_right"
    else:
      m_type = "straight"
  elif raw_type in ("arrive", "depart", "notification"):
    m_type = "straight"
  elif has_left:
    m_type = "turn_left"
  elif has_right:
    m_type = "turn_right"
  else:
    m_type = "straight"

  road_name = str(getattr(nav_instruction, "maneuverPrimaryText", "") or "").strip()
  return {
    "maneuver_type": m_type,
    "distance_m": float(dist),
    "target_speed_mps": None,
    "road_name": road_name,
  }


def _maneuver_speed(m: Mapping[str, Any]) -> float | None:
  m_type = m["maneuver_type"]
  if m["target_speed_mps"] is not None:
    return float(m["target_speed_mps"])
  if m_type.startswith("exit_"):
    return DEFAULT_EXIT_SPEED
  if m_type.startswith("turn_"):
    return DEFAULT_TURN_SPEED
  return None


def _noop(hud: str = "") -> NavPlanResult:
  return NavPlanResult(NAV_NO_LIMIT_SPEED, 0.0, "none", False, hud, False)


def compute_nav_plan(maneuver: Mapping[str, Any] | None, v_ego: float, left_blindspot: bool = False,
                     right_blindspot: bool = False, steering_pressed: bool = False, maneuver_ready: bool = True) -> NavPlanResult:
  m = parse_maneuver(maneuver)
  if m is None:
    return _noop()
  v_ego = min(max(_f(v_ego, 0.0), 0.0), MAX_SPEED_MPS)
  m_type = m["maneuver_type"]
  dist = m["distance_m"]
  road = m["road_name"]
  if dist < PASSED_MANEUVER_DIST:
    return _noop()

  # ---- Kinematic speed plan ----
  v_man = _maneuver_speed(m)
  d_eff = min(max(dist, MIN_DIST), MAX_DIST_M)
  if v_man is None:
    v_target = NAV_NO_LIMIT_SPEED
    a_target = 0.0
  else:
    v_man = min(max(_f(v_man, 0.0), 0.0), MAX_SPEED_MPS)
    v_target = min(math.sqrt(v_man ** 2 + 2.0 * A_COMFORT * d_eff), NAV_NO_LIMIT_SPEED)
    a_target = 0.0
    if v_ego > v_man:
      a_req = (v_man ** 2 - v_ego ** 2) / (2.0 * d_eff)
      if a_req <= -A_ONSET or v_ego > v_target:
        a_target = max(a_req, -A_NAV_MAX_DECEL)

  # ---- Desire conditioning (SWA_01 blind-spot gated) ----
  desire = "none"
  side = ""
  if m_type.startswith("turn_"):
    if dist <= TURN_DESIRE_DIST:
      desire = "turnRight" if m_type == "turn_right" else "turnLeft"
  elif m_type.startswith("lane_change_"):
    if dist <= max(LANE_CHANGE_MIN_WINDOW, LANE_CHANGE_WINDOW_TIME * v_ego):
      side = m_type.rsplit("_", 1)[1]
  elif m_type.startswith("exit_"):
    if dist <= EXIT_DESIRE_DIST:
      side = m_type.rsplit("_", 1)[1]

  blocked_by_bsm = False
  if side:
    blindspot = left_blindspot if side == "left" else right_blindspot
    if blindspot:
      blocked_by_bsm = True
    else:
      desire = "laneChangeLeft" if side == "left" else "laneChangeRight"

  if not maneuver_ready:
    desire = "none"
  driver_override = bool(steering_pressed) and desire != "none"
  if driver_override:
    desire = "none"

  torque_advisory = m_type.startswith("turn_")

  # ---- zh-TW HUD ----
  where = road if road else ""
  dist_txt = f"{max(dist, 0.0):.0f} 公尺" if dist >= 1.0 else "現在"
  hud = f"{dist_txt}後{_ZH_ACTION[m_type]}" if dist >= 1.0 else f"{dist_txt}{_ZH_ACTION[m_type]}"
  if where:
    hud += f"・{where}"
  if v_man is not None and a_target < 0.0:
    hud += f"，減速至 {v_man * 3.6:.0f} km/h"
  if not maneuver_ready:
    hud += "，暫緩變換車道"
  elif blocked_by_bsm:
    hud += f"，{'左' if side == 'left' else '右'}後方盲點有車，暫緩變換車道"
  if driver_override:
    hud += "，駕駛轉向接管中"
  if torque_advisory:
    hud += f"，急彎請協助轉向（EPS 上限 {MQB_EPS_TORQUE_LIMIT_NM:.2f} Nm）"

  return NavPlanResult(
    v_target_nav=float(v_target),
    a_target_nav=float(a_target),
    desire=desire,
    lane_change_blocked_by_bsm=blocked_by_bsm,
    hud_text_zh_tw=hud,
    torque_boundary_advisory=torque_advisory,
  )


_FROM_PARAMS = object()


class TurnByTurnController:
  """Stateful Turn-by-Turn controller reading `TurnByTurnEnabled` / `NavManeuverJson` Params.

  While the same maneuver stays published, the remaining distance is dead-reckoned from v_ego so the
  plan keeps converging between (slow) navigation updates.
  """

  PARAM_REFRESH_S = 1.0

  def __init__(self, dt: float = 0.05, params=None):
    self.dt = max(_f(dt, 0.05), 0.0)
    self._params = params
    if self._params is None:
      try:
        from openpilot.common.params import Params
        self._params = Params()
      except Exception:
        self._params = None
    self._param_timer = math.inf  # force a read on first update
    self._enabled_param = True
    self._maneuver_param: Any = None
    self._active_key: str | None = None
    self._travelled = 0.0
    self.last_result: NavPlanResult = _noop()

  def _refresh_params(self) -> None:
    if self._params is None:
      return
    self._enabled_param = _read_bool_param(self._params, "TurnByTurnEnabled", True)
    try:
      self._maneuver_param = self._params.get("NavManeuverJson", return_default=True)
    except Exception:
      self._maneuver_param = None

  def update(self, v_ego: float, left_blindspot: bool = False, right_blindspot: bool = False,
             steering_pressed: bool = False, maneuver: Any = _FROM_PARAMS, enabled: bool | None = None,
             dt: float | None = None, maneuver_ready: bool = True) -> NavPlanResult:
    step_dt = max(_f(self.dt if dt is None else dt, self.dt), 0.0)
    if enabled is None or maneuver is _FROM_PARAMS:
      self._refresh_params()

    is_enabled = self._enabled_param if enabled is None else bool(enabled)
    raw = self._maneuver_param if maneuver is _FROM_PARAMS else maneuver
    m = parse_maneuver(raw) if is_enabled else None
    if m is None:
      self._active_key = None
      self._travelled = 0.0
      self.last_result = _noop()
      return self.last_result

    key = json.dumps(m, sort_keys=True, ensure_ascii=False)
    if key != self._active_key:
      self._active_key = key
      self._travelled = 0.0
    m = dict(m, distance_m=m["distance_m"] - self._travelled)
    self.last_result = compute_nav_plan(m, v_ego, left_blindspot, right_blindspot, steering_pressed, maneuver_ready)
    self._travelled += min(max(_f(v_ego, 0.0), 0.0), MAX_SPEED_MPS) * step_dt
    return self.last_result
