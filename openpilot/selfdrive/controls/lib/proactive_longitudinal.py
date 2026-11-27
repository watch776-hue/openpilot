"""Proactive cut-in anticipation & early smooth red-light / queue deceleration (F20).

Audi Q3 (2024 MQB, ~1.7 t SUV) longitudinal preview layer that sits on top of the regular
LongitudinalPlanner output:

1. Proactive Cut-In Anticipation: adjacent-lane targets (1.1 m <= |y_rel| <= 3.8 m,
   0.5 m < d_rel <= 65 m) that move laterally toward the ego lane immediately clamp the maximum
   positive acceleration to 0.0 m/s^2 and command a smooth early gap-opening deceleration
   (-0.35 .. -1.85 m/s^2) scaled by lateral closing speed, relative speed and gap deficit.
2. Early Smooth Red-Light / Queue Deceleration: a stop point (E2E stop line / red light or the tail
   of a stationary queue) inside the preview horizon (125 / 100 / 80 m for Comfort / Standard /
   Sport) starts an immediate coast-down that blends into a linear (constant-deceleration family)
   stopping profile -(v^2) / (2 * (d - buffer)) with an SUV comfort margin, so braking pressure
   decreases toward the stop line instead of nose-diving late.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ACCEL_MIN = -3.5
ACCEL_MAX = 2.0
MAX_SPEED_MPS = 200.0        # [m/s] upper bound before squaring to prevent OverflowError

# ---- Cut-in corridor (adjacent lane relative to ego centreline) ----
CUT_IN_Y_MIN = 1.1           # |y_rel| below this the target is already in our path (handled by lead MPC)
CUT_IN_Y_MAX = 3.8           # |y_rel| above this the target is beyond the adjacent lane
CUT_IN_D_MIN = 0.5           # targets at/behind our bumper are ignored
CUT_IN_D_MAX = 65.0
CUT_IN_V_LAT_MIN = 0.25      # inward lateral closing speed that signals a cut-in
ENCROACH_Y = 2.1             # a target this close laterally ...
ENCROACH_V_LAT_MIN = 0.10    # ... only needs this much inward drift
CUT_IN_DECEL_MIN = 0.35
CUT_IN_DECEL_MAX = 1.85
CUT_IN_MIN_GAP = 5.0         # [m] absolute minimum gap used in kinematic terms
CUT_IN_LAT_GAIN = 0.8        # [m/s^2 per m/s] lateral urgency gain
CUT_IN_GAP_GAIN = 1.0        # [m/s^2] at 100 % gap deficit
CUT_IN_MIN_TTC = 0.05        # [s] one control step; a target already at the lane boundary is imminent
CUT_IN_HOLD_TIME = 1.0       # [s] stateful controller keeps the throttle clamp after a detection drops

# ---- Early stop (red light / stationary queue) ----
EARLY_STOP_MIN_SPEED = 1.5   # [m/s] below this the regular stopping logic owns the vehicle
COAST_DECEL = 0.35           # [m/s^2] gentle lift-off coast when cruising
COAST_MIN_SPEED = 13.8       # [m/s] (50 km/h) cruising speed where the coast floor applies


@dataclass(frozen=True)
class PreviewProfile:
  horizon_m: float       # stop preview horizon
  stop_buffer_m: float   # stop this far before the stop line / queue tail
  margin: float          # SUV comfort margin (>1 decelerates earlier, tapers toward the line)
  time_gap_s: float      # desired time gap to a cutting-in vehicle


# AudiQ3LongitudinalPreview: 0 = Comfort Early Preview (default), 1 = Standard, 2 = Sport
PREVIEW_PROFILES = (
  PreviewProfile(horizon_m=125.0, stop_buffer_m=4.5, margin=1.15, time_gap_s=1.8),
  PreviewProfile(horizon_m=100.0, stop_buffer_m=4.0, margin=1.08, time_gap_s=1.5),
  PreviewProfile(horizon_m=80.0, stop_buffer_m=3.5, margin=1.0, time_gap_s=1.3),
)


@dataclass
class ProactiveAccelResult:
  a_target: float
  a_max_clamp: float
  cut_in_detected: bool
  cut_in_ttc_s: float | None
  early_stop_active: bool
  reason_zh_tw: str


def _f(x, fallback: float = 0.0) -> float:
  try:
    xf = float(x)
  except (TypeError, ValueError):
    return fallback
  return xf if math.isfinite(xf) else fallback


def get_preview_profile(preview_profile: int | PreviewProfile) -> PreviewProfile:
  if isinstance(preview_profile, PreviewProfile):
    return preview_profile
  try:
    idx = int(preview_profile)
  except (TypeError, ValueError):
    idx = 0
  return PREVIEW_PROFILES[min(max(idx, 0), len(PREVIEW_PROFILES) - 1)]


def evaluate_cut_in_target(v_ego: float, target: Mapping[str, float], profile: PreviewProfile) -> tuple[float, float] | None:
  """Returns (gap-opening deceleration magnitude, lateral time-to-entry) or None when the target is not cutting in."""
  v_ego = min(max(_f(v_ego, 0.0), 0.0), MAX_SPEED_MPS)
  d_rel = _f(target.get("d_rel"), -1.0)
  y_rel = _f(target.get("y_rel"), 0.0)
  v_rel = min(max(_f(target.get("v_rel"), 0.0), -MAX_SPEED_MPS), MAX_SPEED_MPS)  # target - ego speed
  v_y_rel = _f(target.get("v_y_rel"), 0.0)
  abs_y = abs(y_rel)

  if not (CUT_IN_Y_MIN <= abs_y <= CUT_IN_Y_MAX and CUT_IN_D_MIN < d_rel <= CUT_IN_D_MAX):
    return None
  v_lat_closing = min(-math.copysign(1.0, y_rel) * v_y_rel, MAX_SPEED_MPS)
  closing = v_lat_closing >= CUT_IN_V_LAT_MIN or (abs_y <= ENCROACH_Y and v_lat_closing >= ENCROACH_V_LAT_MIN)
  if not closing:
    return None

  # Time until the target centre reaches the ego path boundary.
  ttc = max((abs_y - CUT_IN_Y_MIN) / v_lat_closing, CUT_IN_MIN_TTC)

  # Predicted longitudinal gap when the target enters our lane.
  d_entry = max(d_rel + v_rel * ttc, 0.0)
  d_desired = max(v_ego * profile.time_gap_s, CUT_IN_MIN_GAP)
  gap_term = CUT_IN_GAP_GAIN * min(max(d_desired - d_entry, 0.0) / d_desired, 1.0)
  # Kinematic deceleration needed to match the target's speed before the minimum gap.
  rel_term = (v_rel ** 2) / (2.0 * max(d_entry - CUT_IN_MIN_GAP, 1.0)) if v_rel < 0.0 else 0.0
  lat_term = CUT_IN_LAT_GAIN * max(v_lat_closing - ENCROACH_V_LAT_MIN, 0.0)

  decel = min(max(CUT_IN_DECEL_MIN + gap_term + rel_term + lat_term, CUT_IN_DECEL_MIN), CUT_IN_DECEL_MAX)
  return decel, ttc


def compute_early_stop_accel(v_ego: float, stop_distance_m: float | None, profile: PreviewProfile) -> float | None:
  """Early linear stopping acceleration, or None when no stop point is inside the preview horizon."""
  if stop_distance_m is None:
    return None
  v_ego = min(max(_f(v_ego, 0.0), 0.0), MAX_SPEED_MPS)
  d_stop = _f(stop_distance_m, math.inf)
  if not math.isfinite(d_stop) or d_stop < 0.0 or d_stop > profile.horizon_m or v_ego <= EARLY_STOP_MIN_SPEED:
    return None
  d_eff = max(d_stop - profile.stop_buffer_m, 1.0)
  a_stop = -profile.margin * (v_ego ** 2) / (2.0 * d_eff)
  if v_ego >= COAST_MIN_SPEED:
    a_stop = min(a_stop, -COAST_DECEL)
  return max(a_stop, ACCEL_MIN)


def compute_proactive_accel(v_ego: float, a_desired: float, adjacent_targets: Sequence[Mapping[str, float]] = (),
                            stop_distance_m: float | None = None, preview_profile: int | PreviewProfile = 0) -> ProactiveAccelResult:
  v_ego = min(max(_f(v_ego), 0.0), MAX_SPEED_MPS)
  a_desired = min(max(_f(a_desired), ACCEL_MIN), ACCEL_MAX)
  profile = get_preview_profile(preview_profile)

  a_max_clamp = ACCEL_MAX
  a_target = a_desired
  reasons: list[str] = []

  # 1. Proactive cut-in anticipation
  worst_decel = 0.0
  min_ttc: float | None = None
  worst_side = ""
  for tgt in adjacent_targets or ():
    res = evaluate_cut_in_target(v_ego, tgt, profile)
    if res is None:
      continue
    decel, ttc = res
    min_ttc = ttc if min_ttc is None else min(min_ttc, ttc)
    if decel > worst_decel:
      worst_decel = decel
      worst_side = "左" if _f(tgt.get("y_rel")) > 0.0 else "右"
  cut_in_detected = min_ttc is not None
  if cut_in_detected:
    a_max_clamp = 0.0
    a_target = min(a_target, -worst_decel)
    reasons.append(f"偵測{worst_side}側車輛切入（約 {min_ttc:.1f} 秒），停止加速並提前減速拉開車距")

  # 2. Early smooth red-light / stationary queue deceleration
  a_stop = compute_early_stop_accel(v_ego, stop_distance_m, profile)
  early_stop_active = a_stop is not None
  if a_stop is not None:
    a_max_clamp = min(a_max_clamp, 0.0)
    a_target = min(a_target, a_stop)
    reasons.append(f"前方 {_f(stop_distance_m):.0f} 公尺紅燈或停止車流，提早滑行並線性減速")

  a_target = min(max(min(a_target, a_max_clamp), ACCEL_MIN), ACCEL_MAX)
  return ProactiveAccelResult(
    a_target=float(a_target),
    a_max_clamp=float(a_max_clamp),
    cut_in_detected=cut_in_detected,
    cut_in_ttc_s=None if min_ttc is None else float(min_ttc),
    early_stop_active=early_stop_active,
    reason_zh_tw="；".join(reasons),
  )


def _read_preview_profile_param(params) -> int:
  if params is None:
    return 0
  try:
    val = params.get("AudiQ3LongitudinalPreview", return_default=True)
  except Exception:
    return 0
  if val is None:
    return 0
  if isinstance(val, bytes):
    val = val.decode(errors="ignore")
  try:
    return int(val)
  except (TypeError, ValueError):
    return 0


class ProactiveLongitudinalController:
  """Stateful wrapper around compute_proactive_accel.

  Adds a CUT_IN_HOLD_TIME throttle-clamp hysteresis so a flickering adjacent track cannot re-enable
  acceleration into a vehicle that is in the middle of cutting in, and reads the
  AudiQ3LongitudinalPreview Param when no explicit profile is passed.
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
    self._profile = _read_preview_profile_param(self._params)
    self._param_timer = 0.0
    self.cut_in_hold_timer = 0.0
    self.last_result: ProactiveAccelResult | None = None

  def reset(self) -> None:
    self.cut_in_hold_timer = 0.0
    self.last_result = None

  @property
  def preview_profile(self) -> int:
    return self._profile

  def update(self, v_ego: float, a_desired: float, adjacent_targets: Sequence[Mapping[str, float]] = (),
             stop_distance_m: float | None = None, preview_profile: int | None = None,
             dt: float | None = None) -> ProactiveAccelResult:
    step_dt = max(_f(self.dt if dt is None else dt, self.dt), 0.0)
    if preview_profile is None:
      self._profile = _read_preview_profile_param(self._params)
      profile = get_preview_profile(self._profile)
    else:
      profile = get_preview_profile(preview_profile)

    res = compute_proactive_accel(v_ego, a_desired, adjacent_targets, stop_distance_m, profile)
    if res.cut_in_detected:
      self.cut_in_hold_timer = CUT_IN_HOLD_TIME
    elif self.cut_in_hold_timer > 0.0:
      self.cut_in_hold_timer = max(self.cut_in_hold_timer - step_dt, 0.0)
      res = ProactiveAccelResult(
        a_target=min(res.a_target, 0.0),
        a_max_clamp=min(res.a_max_clamp, 0.0),
        cut_in_detected=False,
        cut_in_ttc_s=None,
        early_stop_active=res.early_stop_active,
        reason_zh_tw=res.reason_zh_tw or "旁車切入後保持收油，確認車距中",
      )
    self.last_result = res
    return res
