from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.auto_overtake import AutoOvertakeController, OvertakePlanResult
from openpilot.selfdrive.controls.lib.longitudinal_planner import extract_adjacent_targets, extract_stop_distance
from openpilot.selfdrive.controls.lib.proactive_longitudinal import ProactiveAccelResult, ProactiveLongitudinalController
from openpilot.selfdrive.controls.lib.turn_by_turn import (
  MQB_EPS_TORQUE_LIMIT_NM,
  NavPlanResult,
  compute_nav_plan,
  maneuver_from_nav_instruction,
  parse_maneuver,
)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

CARD_BG = rl.Color(15, 20, 28, 210)
CARD_BORDER = rl.Color(255, 255, 255, 85)
NAV_ACCENT = rl.Color(56, 139, 253, 255)
WARN_AMBER = rl.Color(227, 155, 28, 255)
WARN_RED = rl.Color(218, 54, 51, 255)
EXEC_GREEN = rl.Color(46, 160, 67, 255)
EARLY_STOP_CYAN = rl.Color(38, 166, 198, 255)
TEXT_WHITE = rl.WHITE
TEXT_LIGHT = rl.Color(220, 228, 236, 255)

_MANEUVER_ARROWS = {
  "exit_right": "↗",
  "exit_left": "↖",
  "turn_right": "→",
  "turn_left": "←",
  "lane_change_right": "→",
  "lane_change_left": "←",
  "straight": "↑",
}

_PREVIEW_PROFILE_LABELS = {
  0: tr_noop("Preview: Early Comfort"),
  1: tr_noop("Preview: Standard"),
  2: tr_noop("Preview: Sport"),
}


def _safe_param_bool(params: Params | None, key: str, default: bool) -> bool:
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
  return str(val).strip().lower() not in ("0", "false", "no", "off", "")


def _safe_param_int(params: Params | None, key: str, default: int) -> int:
  if params is None:
    return default
  try:
    val = params.get(key, return_default=True)
    return int(val) if val is not None and str(val).strip() != "" else default
  except Exception:
    return default


def _draw_fitted_text(font: rl.Font, text: str, x: float, y: float, font_size: float, max_width: float, color: rl.Color) -> None:
  """Draw text scaled down slightly or wrapped/truncated cleanly so it never overflows the card border."""
  if not text or max_width <= 20:
    return
  size = font_size
  measured = measure_text_cached(font, text, size)
  if measured.x > max_width and size > 18:
    scale = max(18.0 / size, max_width / max(measured.x, 1.0))
    size = max(18.0, size * scale)
    measured = measure_text_cached(font, text, size)
  render_text = text
  if measured.x > max_width:
    lo, hi = 1, len(text)
    while lo < hi:
      mid = (lo + hi + 1) // 2
      if measure_text_cached(font, text[:mid] + "…", size).x <= max_width:
        lo = mid
      else:
        hi = mid - 1
    render_text = text[:max(lo, 1)] + "…"
  rl.draw_text_ex(font, render_text, rl.Vector2(x, y), size, 0, color)


class TurnByTurnHudCard(Widget):
  """F18 Turn-by-Turn Navigation HUD card (reads NavManeuverJson / live navInstruction or explicit plan)."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_medium = gui_app.font(FontWeight.MEDIUM)
    self._font_normal = gui_app.font(FontWeight.NORMAL)

    self._override_active = False
    self.maneuver: dict[str, Any] | None = None
    self.nav_plan: NavPlanResult | None = None
    self._last_param_check = 0.0

  def set_nav_state(
    self,
    maneuver: Mapping[str, Any] | str | None,
    nav_plan: NavPlanResult | None = None,
    *,
    v_ego: float = 0.0,
    left_blindspot: bool = False,
    right_blindspot: bool = False,
  ) -> None:
    """Explicitly inject a maneuver / NavPlanResult (used by simulation or direct HUD rendering)."""
    self._override_active = True
    self.maneuver = parse_maneuver(maneuver)
    if nav_plan is not None:
      self.nav_plan = nav_plan
    elif self.maneuver is not None:
      self.nav_plan = compute_nav_plan(self.maneuver, v_ego, left_blindspot, right_blindspot)
    else:
      self.nav_plan = None

  def clear_override(self) -> None:
    self._override_active = False

  def refresh_from_params(
    self,
    v_ego: float = 0.0,
    left_blindspot: bool = False,
    right_blindspot: bool = False,
    live_nav_instruction: Any = None,
  ) -> NavPlanResult | None:
    if not _safe_param_bool(self._params, "TurnByTurnEnabled", True):
      self.maneuver = None
      self.nav_plan = None
      return None
    try:
      raw = self._params.get("NavManeuverJson", return_default=True)
    except Exception:
      raw = ""
    self.maneuver = parse_maneuver(raw)
    if self.maneuver is None and live_nav_instruction is not None:
      self.maneuver = maneuver_from_nav_instruction(live_nav_instruction)
    if self.maneuver is None:
      self.nav_plan = None
      return None
    self.nav_plan = compute_nav_plan(self.maneuver, v_ego, left_blindspot, right_blindspot)
    return self.nav_plan

  def _update_state(self) -> None:
    if self._override_active:
      return
    now = time.monotonic()
    if now - self._last_param_check < 0.2:
      return
    self._last_param_check = now

    v_ego = 0.0
    left_bsm = False
    right_bsm = False
    live_nav = None
    try:
      if ui_state.received_since_started("carState"):
        cs = ui_state.sm["carState"]
        v_ego = float(cs.vEgo)
        left_bsm = bool(cs.leftBlindspot)
        right_bsm = bool(cs.rightBlindspot)
      if ui_state.sm.valid.get("navInstruction", False) and ui_state.sm.alive.get("navInstruction", False):
        live_nav = ui_state.sm["navInstruction"]
    except Exception:
      pass
    self.refresh_from_params(
      v_ego=v_ego,
      left_blindspot=left_bsm,
      right_blindspot=right_bsm,
      live_nav_instruction=live_nav,
    )

  def _render(self, rect: rl.Rectangle) -> None:
    if self.nav_plan is None or not self.nav_plan.hud_text_zh_tw:
      return

    m_type = self.maneuver["maneuver_type"] if self.maneuver else "straight"
    arrow = _MANEUVER_ARROWS.get(m_type, "↑")
    dist_m = self.maneuver["distance_m"] if self.maneuver else 0.0
    road_name = self.maneuver.get("road_name", "") if self.maneuver else ""

    accent = WARN_RED if self.nav_plan.lane_change_blocked_by_bsm else (
      WARN_AMBER if self.nav_plan.torque_boundary_advisory else NAV_ACCENT
    )
    rl.draw_rectangle_rounded(rect, 0.14, 14, CARD_BG)
    rl.draw_rectangle_rounded_lines_ex(rect, 0.14, 14, 4, accent)

    x = rect.x + 22
    y = rect.y + 18
    max_w = max(rect.width - 44.0, 120.0)

    header = f"{arrow}  {tr('Turn-by-Turn Nav')}"
    if dist_m >= 1.0:
      header += f" · {dist_m:.0f} m"
    _draw_fitted_text(self._font_bold, header, x, y, 34, max_w, accent)

    y += 46
    _draw_fitted_text(self._font_medium, self.nav_plan.hud_text_zh_tw, x, y, 28, max_w, TEXT_WHITE)

    y += 42
    sub_parts = []
    if road_name:
      sub_parts.append(road_name)
    if math.isfinite(self.nav_plan.v_target_nav) and self.nav_plan.v_target_nav < 69.0:
      sub_parts.append(f"{tr('Target')}: {self.nav_plan.v_target_nav * CV.MS_TO_KPH:.0f} km/h")
    if self.nav_plan.lane_change_blocked_by_bsm:
      sub_parts.append(tr("Blindspot Blocked"))
    elif self.nav_plan.torque_boundary_advisory:
      sub_parts.append(f"EPS ≤ {MQB_EPS_TORQUE_LIMIT_NM:.2f} Nm")

    if sub_parts:
      _draw_fitted_text(self._font_normal, "  |  ".join(sub_parts), x, y, 24, max_w, TEXT_LIGHT)


class AutoOvertakeHudIndicator(Widget):
  """F19 Highway Auto-Overtake & SWA_01 Blind-Spot Status Indicator."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self._controller = AutoOvertakeController(dt=0.05, params=self._params)
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_normal = gui_app.font(FontWeight.NORMAL)

    self._override_active = False
    self.overtake_result: OvertakePlanResult | None = None
    self.left_blindspot = False
    self.right_blindspot = False
    self._last_update_t: float | None = None

  def set_overtake_result(
    self,
    result: OvertakePlanResult | None,
    *,
    left_blindspot: bool = False,
    right_blindspot: bool = False,
  ) -> None:
    self._override_active = True
    self.overtake_result = result
    self.left_blindspot = bool(left_blindspot)
    self.right_blindspot = bool(right_blindspot)

  def clear_override(self) -> None:
    self._override_active = False

  def _update_state(self) -> None:
    if self._override_active:
      return
    now = time.monotonic()
    elapsed = 0.05 if self._last_update_t is None else (now - self._last_update_t)
    dt = min(elapsed, 0.2) if elapsed >= 0.005 else 0.05
    self._last_update_t = now
    try:
      if not ui_state.received_since_started("carState"):
        self.overtake_result = None
        self.left_blindspot = False
        self.right_blindspot = False
        return
      cs = ui_state.sm["carState"]
      self.left_blindspot = bool(cs.leftBlindspot)
      self.right_blindspot = bool(cs.rightBlindspot)

      has_lead = False
      v_lead = 0.0
      d_lead = 100.0
      if ui_state.received_since_started("radarState"):
        lead = ui_state.sm["radarState"].leadOne
        has_lead = bool(lead.present)
        v_lead = float(lead.vLead)
        d_lead = float(lead.dRel)

      model_v2 = (
        ui_state.sm["modelV2"]
        if ui_state.sm.seen.get("modelV2", False) and ui_state.received_since_started("modelV2")
        else None
      )
      lat_active = bool(ui_state.engaged)
      self.overtake_result = self._controller.update(
        v_ego=float(cs.vEgo),
        v_cruise=float(cs.vCruise) * CV.KPH_TO_MS if float(cs.vCruise) < 250.0 else 0.0,
        has_lead=has_lead,
        v_lead=v_lead,
        d_lead=d_lead,
        left_blinker=bool(cs.leftBlinker),
        right_blinker=bool(cs.rightBlinker),
        left_blindspot=self.left_blindspot,
        right_blindspot=self.right_blindspot,
        lateral_active=lat_active,
        steering_pressed=bool(cs.steeringPressed),
        brake_pressed=bool(cs.brakePressed),
        model_v2=model_v2,
        dt=dt,
      )
    except Exception:
      pass

  def active_banner(self) -> tuple[str, str, rl.Color] | None:
    res = self.overtake_result
    if res is not None and res.state != "idle":
      if res.state == "blocked_bsm":
        return (tr("Blindspot Warning — Overtake Blocked"), res.warning_zh_tw or res.hud_status_zh_tw, WARN_RED)
      if res.state == "blocked_lane":
        return (tr("Adjacent Lane Unsafe — Overtake Blocked"), res.warning_zh_tw or res.hud_status_zh_tw, WARN_AMBER)
      if res.state == "countdown":
        return (f"{tr('Auto Overtake Countdown')} {res.countdown_sec:.1f}s", res.hud_status_zh_tw, NAV_ACCENT)
      if res.state == "executing":
        return (tr("Auto Overtake / Lane Change Active"), res.hud_status_zh_tw, EXEC_GREEN)

    if self.left_blindspot or self.right_blindspot:
      sides = []
      if self.left_blindspot:
        sides.append(tr("Left"))
      if self.right_blindspot:
        sides.append(tr("Right"))
      side_txt = " / ".join(sides)
      return (tr("Blindspot Occupied"), f"{side_txt} SWA_01 盲點偵測來車", WARN_RED)
    return None

  def _render(self, rect: rl.Rectangle) -> None:
    banner = self.active_banner()
    if banner is None:
      return
    title, subtitle, accent = banner
    rl.draw_rectangle_rounded(rect, 0.2, 12, CARD_BG)
    rl.draw_rectangle_rounded_lines_ex(rect, 0.2, 12, 4, accent)

    x = rect.x + 20
    y = rect.y + 14
    max_w = max(rect.width - 40.0, 100.0)
    _draw_fitted_text(self._font_bold, title, x, y, 30, max_w, accent)
    if subtitle:
      _draw_fitted_text(self._font_normal, subtitle, x, y + 38, 24, max_w, TEXT_WHITE)


class ProactiveLongitudinalHudIndicator(Widget):
  """F20 Proactive Cut-In Anticipation & Early Red-Light Deceleration HUD Indicator."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self._controller = ProactiveLongitudinalController(dt=0.05, params=self._params)
    self._lead_y_hist: dict[str, tuple[float, float]] = {}
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_normal = gui_app.font(FontWeight.NORMAL)

    self._override_active = False
    self.proactive_result: ProactiveAccelResult | None = None
    self._preview_profile: int = _safe_param_int(self._params, "AudiQ3LongitudinalPreview", 0)
    self._last_param_check = 0.0
    self._last_update_t: float | None = None

  def set_proactive_result(self, result: ProactiveAccelResult | None, preview_profile: int | None = None) -> None:
    self._override_active = True
    self.proactive_result = result
    if preview_profile is not None:
      self._preview_profile = int(preview_profile)

  def clear_override(self) -> None:
    self._override_active = False

  def _update_state(self) -> None:
    if self._override_active:
      return
    now = time.monotonic()
    elapsed = 0.05 if self._last_update_t is None else (now - self._last_update_t)
    dt = min(elapsed, 0.2) if elapsed >= 0.005 else 0.05
    self._last_update_t = now
    if now - self._last_param_check >= 0.5:
      self._last_param_check = now
      self._preview_profile = _safe_param_int(self._params, "AudiQ3LongitudinalPreview", 0)

    try:
      if not ui_state.received_since_started("carState") or not ui_state.has_longitudinal_control:
        self.proactive_result = None
        self._lead_y_hist.clear()
        return
      cs = ui_state.sm["carState"]
      v_ego = float(cs.vEgo)
      model_v2 = (
        ui_state.sm["modelV2"]
        if ui_state.sm.seen.get("modelV2", False) and ui_state.received_since_started("modelV2")
        else None
      )
      radar_state = (
        ui_state.sm["radarState"]
        if ui_state.sm.seen.get("radarState", False) and ui_state.received_since_started("radarState")
        else None
      )
      exp_mode = _safe_param_bool(self._params, "ExperimentalMode", True)
      adj = extract_adjacent_targets(model_v2, radar_state, v_ego, lead_y_hist=self._lead_y_hist, dt=max(dt, 0.02))
      stop_m = extract_stop_distance(model_v2, radar_state, v_ego, exp_mode)
      res = self._controller.update(
        v_ego=v_ego,
        a_desired=float(cs.aEgo),
        adjacent_targets=adj,
        stop_distance_m=stop_m,
        preview_profile=self._preview_profile,
        dt=dt,
      )
      self.proactive_result = res if (res.cut_in_detected or res.early_stop_active or bool(res.reason_zh_tw)) else None
    except Exception:
      pass

  def active_banner(self) -> tuple[str, str, rl.Color] | None:
    res = self.proactive_result
    if res is not None:
      if res.cut_in_detected:
        ttc_txt = f" (TTC {res.cut_in_ttc_s:.1f}s)" if res.cut_in_ttc_s is not None else ""
        return (f"{tr('Cut-in Anticipation Decel')}{ttc_txt}", res.reason_zh_tw, WARN_AMBER)
      if res.early_stop_active:
        return (tr("Early Red-Light Deceleration"), res.reason_zh_tw, EARLY_STOP_CYAN)
      if res.reason_zh_tw:
        return (tr("Proactive Throttle Hold"), res.reason_zh_tw, EARLY_STOP_CYAN)

    if ui_state.has_longitudinal_control:
      label = _PREVIEW_PROFILE_LABELS.get(self._preview_profile, _PREVIEW_PROFILE_LABELS[0])
      return (tr(label), "", CARD_BORDER)
    return None

  def _render(self, rect: rl.Rectangle) -> None:
    banner = self.active_banner()
    if banner is None:
      return
    title, subtitle, accent = banner
    if not subtitle:
      # Compact status chip
      chip_size = measure_text_cached(self._font_normal, title, 26)
      chip_rect = rl.Rectangle(rect.x, rect.y, max(chip_size.x + 36, 220), 48)
      rl.draw_rectangle_rounded(chip_rect, 0.35, 10, CARD_BG)
      rl.draw_rectangle_rounded_lines_ex(chip_rect, 0.35, 10, 2, accent)
      rl.draw_text_ex(self._font_normal, title, rl.Vector2(chip_rect.x + 18, chip_rect.y + 10), 26, 0, TEXT_LIGHT)
      return

    rl.draw_rectangle_rounded(rect, 0.2, 12, CARD_BG)
    rl.draw_rectangle_rounded_lines_ex(rect, 0.2, 12, 4, accent)
    x = rect.x + 20
    y = rect.y + 14
    max_w = max(rect.width - 40.0, 100.0)
    _draw_fitted_text(self._font_bold, title, x, y, 30, max_w, accent)
    _draw_fitted_text(self._font_normal, subtitle, x, y + 38, 24, max_w, TEXT_WHITE)


class AudiQ3OnroadHud(Widget):
  """Composite onroad HUD overlay for Audi Q3 F18 (Nav), F19 (Overtake/BSM) & F20 (Preview)."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self.turn_by_turn_card = TurnByTurnHudCard(self._params)
    self.overtake_indicator = AutoOvertakeHudIndicator(self._params)
    self.proactive_indicator = ProactiveLongitudinalHudIndicator(self._params)

  def _update_state(self) -> None:
    self.turn_by_turn_card._update_state()
    self.overtake_indicator._update_state()
    self.proactive_indicator._update_state()

  def _render(self, rect: rl.Rectangle) -> None:
    # Top-right: Turn-by-Turn Navigation card (F18)
    nav_w = min(680.0, max(rect.width * 0.36, 360.0))
    nav_rect = rl.Rectangle(rect.x + rect.width - nav_w - 45, rect.y + 45, nav_w, 160)
    self.turn_by_turn_card.render(nav_rect)

    # Left stack below MAX set-speed box: F19 Auto-Overtake/BSM & F20 Proactive Preview
    left_x = rect.x + 55
    left_w = min(620.0, max(rect.width * 0.34, 340.0))
    overtake_rect = rl.Rectangle(left_x, rect.y + 275, left_w, 94)
    self.overtake_indicator.render(overtake_rect)

    proactive_y = rect.y + (385 if self.overtake_indicator.active_banner() is not None else 275)
    proactive_rect = rl.Rectangle(left_x, proactive_y, left_w, 94)
    self.proactive_indicator.render(proactive_rect)
