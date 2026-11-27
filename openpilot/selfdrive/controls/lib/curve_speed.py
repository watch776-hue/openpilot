import math
from collections.abc import Sequence

import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.selfdrive.modeld.constants import ModelConstants

MAX_LAT_ACCEL = 2.8
MAX_ACCEL_OFFSET = 0.5
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0

# ---- Audi Q3 (2024 MQB) SUV vision curve speed control (F11) ----
# Max comfortable lateral acceleration per AudiQ3CurveProfile: 0 = Comfort, 1 = Standard, 2 = Sport.
# Lower than sedan values because of the SUV's higher centre of gravity (~1.7 t, more body roll).
SUV_LAT_ACCEL_PROFILES = (1.85, 2.20, 2.60)
# Curvature floor: straight road -> sqrt(a_lat / 1e-4) (136..161 m/s), avoids division by zero.
MIN_CURVATURE = 1e-4
# Road bank compensation is limited to +-0.10 rad (~5.7 deg); adverse camber can at most halve the allowance.
MAX_ROLL_COMPENSATION = 0.10
MIN_LAT_ACCEL_FRACTION = 0.5
# Deceleration assumed available between now and a curve further down the predicted trajectory.
# A curve at distance d only limits the current target speed to sqrt(v_curve^2 + 2 * a * d).
CURVE_PREVIEW_DECEL = 1.0
CURVE_LOOKAHEAD_TIME = 10.0


def _profile_lat_accel(profile: int) -> float:
  try:
    idx = int(profile)
  except (TypeError, ValueError):
    idx = 0
  idx = min(max(idx, 0), len(SUV_LAT_ACCEL_PROFILES) - 1)
  return SUV_LAT_ACCEL_PROFILES[idx]


def _finite(x: float, fallback: float) -> float:
  try:
    xf = float(x)
  except (TypeError, ValueError):
    return fallback
  return xf if math.isfinite(xf) else fallback


def compute_curve_target_speed(curvatures: Sequence[float], speeds: Sequence[float], v_ego: float,
                               roll: float = 0.0, profile: int = 0) -> float:
  """Physics-based SUV curve speed limit (m/s) along the predicted trajectory.

  For every trajectory point i with curvature k_i the steady-state cornering limit is
    v_curve_i = sqrt(a_lat_eff_i / max(|k_i|, 1e-4))
  where a_lat_eff_i = a_lat_max + g * roll * sign(k_i) compensates road bank/camber (same sign
  convention as CurveSpeed: felt lateral accel = v * yaw_rate - g * roll). A point further down the
  trajectory (distance d_i, integrated from `speeds`) only limits the current target to
  sqrt(v_curve_i^2 + 2 * CURVE_PREVIEW_DECEL * d_i), so a distant curve produces a smooth early
  slow-down instead of an immediate speed cap. The returned value is the minimum over the horizon,
  monotonically non-increasing with |curvature|.
  """
  a_lat_max = _profile_lat_accel(profile)
  v_straight = math.sqrt(a_lat_max / MIN_CURVATURE)
  v_ego = max(_finite(v_ego, 0.0), 0.0)

  k = np.array([_finite(c, 0.0) for c in curvatures], dtype=float)
  n = len(k)
  if n == 0:
    return v_straight

  # Pad/truncate planned speeds to the curvature length (mismatched arrays fall back to v_ego).
  v_plan = np.full(n, v_ego, dtype=float)
  for i, s in enumerate(list(speeds)[:n]):
    v_plan[i] = max(_finite(s, v_ego), 0.0)

  if n == ModelConstants.IDX_N:
    t = np.array(ModelConstants.T_IDXS, dtype=float)
  else:
    t = np.linspace(0.0, CURVE_LOOKAHEAD_TIME, n) if n > 1 else np.zeros(1)
  dist = np.concatenate(([0.0], np.cumsum(0.5 * (v_plan[1:] + v_plan[:-1]) * np.diff(t))))

  roll_c = float(np.clip(_finite(roll, 0.0), -MAX_ROLL_COMPENSATION, MAX_ROLL_COMPENSATION))
  a_lat_eff = a_lat_max + ACCELERATION_DUE_TO_GRAVITY * roll_c * np.sign(k)
  a_lat_eff = np.maximum(a_lat_eff, MIN_LAT_ACCEL_FRACTION * a_lat_max)

  v_curve = np.sqrt(a_lat_eff / np.maximum(np.abs(k), MIN_CURVATURE))
  v_allowed = np.sqrt(v_curve ** 2 + 2.0 * CURVE_PREVIEW_DECEL * dist)
  return float(np.min(v_allowed))


class CurveSpeed:
  def __init__(self, dt):
    self.dt = dt
    self.accel_offset = 0.0

  def reset(self):
    self.accel_offset = 0.0

  def update(self, model, roll):
    target = 0.0
    for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
      # lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * (roll + predicted_roll)
      lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll
      if t < LOOKAHEAD_TIME and abs(lat_accel) >= MAX_LAT_ACCEL:
        target = -MAX_ACCEL_OFFSET
        break
    max_step = MAX_OFFSET_JERK * self.dt
    self.accel_offset = float(np.clip(target, self.accel_offset - max_step, self.accel_offset + max_step))
    return self.accel_offset
