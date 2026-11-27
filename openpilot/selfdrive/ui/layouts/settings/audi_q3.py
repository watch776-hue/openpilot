from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.html_render import ElementType, HtmlRenderer
from openpilot.system.ui.widgets.list_view import button_item, multiple_button_item, toggle_item
from openpilot.system.ui.widgets.option_dialog import MultiOptionDialog
from openpilot.system.ui.widgets.scroller_tici import Scroller

VALID_TOPOLOGY_IDS = frozenset({"T1", "T2", "T3", "T4", "T5", "T_RADARLESS"})
VALID_BUS_INDICES = frozenset({0, 1, 2})

HARNESS_MODE_LABELS: tuple[tuple[int, str], ...] = (
  (0, tr_noop("0: AUTO (Auto-Detect)")),
  (1, tr_noop("1: J533_RADAR_BUS2 (Tier 1 Native E2E)")),
  (2, tr_noop("2: DUALTAP_RADAR_BUS1 (Tier 1 Radar Bus 1)")),
  (3, tr_noop("3: CAMERA_UDS_DISABLE (Tier 2 UDS Radar Silence)")),
  (4, tr_noop("4: CAMERA_STOCK_ACC_SMART_SPEED (Tier 3 Stock ACC)")),
  (5, tr_noop("5: RADARLESS_FORCE_OP_LONG (Tier 1 Radarless E2E)")),
)

HARNESS_MODE_SHORT: dict[int, str] = {
  0: tr_noop("AUTO"),
  1: tr_noop("J533 Bus 2"),
  2: tr_noop("DualTap Bus 1"),
  3: tr_noop("Camera UDS"),
  4: tr_noop("Stock ACC"),
  5: tr_noop("Radarless"),
}

CAR_SELECTED_OPTIONS: tuple[tuple[str, str], ...] = (
  ("", tr_noop("Auto-Detect")),
  ("AUDI_Q3_MK2", tr_noop("2024 Audi Q3 MQB (AUDI_Q3_MK2)")),
)

DESCRIPTIONS = {
  "AudiQ3HarnessMode": tr_noop(
    "Select how your custom MQB harness routes CAN buses and radar. " +
    "AUTO automatically classifies T1-T5 / T_RADARLESS after the panda relay opens. " +
    "Changing this setting will restart openpilot if the car is powered on."
  ),
  "ExperimentalMode": tr_noop(
    "Full End-to-End (E2E) longitudinal driving with automatic red-light braking, " +
    "standstill hold, and green-light launch."
  ),
  "VisionTurnSpeedControl": tr_noop(
    "Automatically slow down before curves based on vision path curvature and road roll."
  ),
  "AudiQ3CurveProfile": tr_noop(
    "Lateral acceleration limit for SUV Vision Turn Speed Control: " +
    "Comfort SUV (1.85 m/s²), Standard (2.20 m/s²), or Sport (2.60 m/s²)."
  ),
  "AudiQ3LongitudinalPreview": tr_noop(
    "Proactive cut-in anticipation and early smooth red-light / stationary queue deceleration sensitivity: " +
    "Early Comfort (125m), Standard (100m), or Sport (80m)."
  ),
  "AlwaysOnLateral": tr_noop(
    "Keep lane centering active (ALKA / MADS) whenever ACC main is on, even after pressing the brake or canceling cruise. " +
    "Immediately disengages on stalk main-off, reverse, door open, or seatbelt unlatched."
  ),
  "AudiQ3TorqueController": tr_noop(
    "Use measured 2024 Audi Q3 MQB lateral torque controller (LatControlTorque) for smoother steering. " +
    "Disable to fall back to legacy PID control."
  ),
  "AudiQ3UdsRadarDisableOptIn": tr_noop(
    "Experimental Tier 2 option for T1 camera-only harnesses: sends parked UDS 0x757->0x7C1 silence to J428 radar " +
    "and spoofs ACC_10/ACC_15. WARNING: Disables factory radar AEB while active; safely falls back to Tier 3 if 0x122 remains live."
  ),
  "TurnByTurnEnabled": tr_noop(
    "Turn-by-Turn navigation assistance: slows ahead of highway exit ramps and urban turns, " +
    "with SWA_01 blind-spot gating and MQB 3.00 Nm EPS sharp-turn advisory."
  ),
  "HighwayAutoOvertake": tr_noop(
    "Automatically overtake slow lead vehicles on highways (>= 75 km/h) after a 1.5s countdown. " +
    "Strictly blocked whenever SWA_01 blind-spot monitor or vision detects an unsafe adjacent lane."
  ),
  "NudgelessLaneChange": tr_noop(
    "Initiate automatic lane change 0.8s after activating a turn signal (>= 45 km/h) without nudging the steering wheel. " +
    "Protected by SWA_01 blind-spot and vision lane clearance checks."
  ),
  "CarSelected": tr_noop(
    "Force car fingerprint recognition (AUDI_Q3_MK2) if custom harness or ECU firmware versions cause fingerprint mismatch."
  ),
}

CARD_BG_COLOR = rl.Color(26, 30, 36, 255)
CARD_BORDER_COLOR = rl.Color(72, 82, 96, 255)
TEXT_PRIMARY = rl.WHITE
TEXT_SECONDARY = rl.Color(200, 210, 220, 255)
TEXT_MUTED = rl.Color(150, 160, 172, 255)
BADGE_TIER_1 = rl.Color(46, 160, 67, 255)
BADGE_TIER_2 = rl.Color(210, 153, 34, 255)
BADGE_TIER_3 = rl.Color(56, 139, 253, 255)
BADGE_UNKNOWN = rl.Color(100, 108, 118, 255)


def _format_bus(bus: int | None) -> str:
  if bus is None:
    return tr("None")
  return f"Bus {bus}"


def parse_detected_topology(raw: str | bytes | Mapping[str, Any] | None) -> dict[str, Any] | None:
  """Safely parse AudiQ3DetectedTopology JSON; returns None for empty or malformed input."""
  if raw is None:
    return None
  if isinstance(raw, bytes):
    try:
      raw = raw.decode("utf-8")
    except UnicodeDecodeError:
      return None
  if isinstance(raw, str):
    if not raw.strip():
      return None
    try:
      data = json.loads(raw)
    except (ValueError, TypeError):
      return None
  elif isinstance(raw, Mapping):
    data = dict(raw)
  else:
    return None

  if not isinstance(data, Mapping):
    return None

  topology_id = data.get("topology_id")
  pt_bus = data.get("pt_bus")
  cam_bus = data.get("cam_bus")
  tier = data.get("longitudinal_tier")
  if (
    not isinstance(topology_id, str)
    or topology_id not in VALID_TOPOLOGY_IDS
    or isinstance(pt_bus, bool)
    or not isinstance(pt_bus, int)
    or pt_bus not in (0, 2)
    or isinstance(cam_bus, bool)
    or not isinstance(cam_bus, int)
    or cam_bus not in (0, 2)
    or pt_bus == cam_bus
    or isinstance(tier, bool)
    or not isinstance(tier, int)
    or tier not in (1, 2, 3)
  ):
    return None

  radar_bus = data.get("radar_bus")
  if radar_bus is not None and (isinstance(radar_bus, bool) or not isinstance(radar_bus, int) or radar_bus not in VALID_BUS_INDICES):
    return None

  bsm_bus = data.get("bsm_bus")
  if bsm_bus is not None and (isinstance(bsm_bus, bool) or not isinstance(bsm_bus, int) or bsm_bus not in VALID_BUS_INDICES):
    return None

  harness_mode = data.get("harness_mode", 0)
  if isinstance(harness_mode, bool) or not isinstance(harness_mode, int) or harness_mode not in range(6):
    harness_mode = 0

  uds_silenced = bool(data.get("uds_radar_silenced", False))
  op_long = data.get("openpilot_longitudinal_enabled")
  if not isinstance(op_long, bool):
    op_long = tier in (1, 2)

  summary_zh_tw = data.get("summary_zh_tw", "")
  if not isinstance(summary_zh_tw, str):
    summary_zh_tw = ""

  return {
    "topology_id": topology_id,
    "harness_mode": harness_mode,
    "pt_bus": pt_bus,
    "cam_bus": cam_bus,
    "radar_bus": radar_bus,
    "bsm_bus": bsm_bus,
    "longitudinal_tier": tier,
    "uds_radar_silenced": uds_silenced,
    "openpilot_longitudinal_enabled": op_long,
    "summary_zh_tw": summary_zh_tw,
  }


def format_topology_diagnostics(raw: str | bytes | Mapping[str, Any] | None) -> dict[str, Any]:
  """Build display-ready diagnostic strings for the TopologyDiagnosticCard."""
  if raw is None or (isinstance(raw, (str, bytes)) and not raw.strip()):
    return {
      "status": "empty",
      "topology_id": "--",
      "longitudinal_tier": None,
      "badge_text": tr("PENDING"),
      "headline": tr("Topology: Waiting for post-relay CAN scan"),
      "bus_map_line": "PT: --  |  CAM: --  |  Radar: --  |  BSM(0x30F): --",
      "flags_line": tr("OP Long: Pending  |  UDS Radar Silence: No"),
      "summary_text": tr("Start the vehicle (ignition ON) or run diagnose_audi_q3_harness.py to populate live custom harness topology diagnostics."),
    }

  parsed = parse_detected_topology(raw)
  if parsed is None:
    return {
      "status": "malformed",
      "topology_id": "ERR",
      "longitudinal_tier": None,
      "badge_text": tr("INVALID"),
      "headline": tr("Topology: Invalid diagnostic data"),
      "bus_map_line": "PT: --  |  CAM: --  |  Radar: --  |  BSM(0x30F): --",
      "flags_line": tr("OP Long: Unknown  |  UDS Radar Silence: Unknown"),
      "summary_text": tr("Stored AudiQ3DetectedTopology JSON is malformed; openpilot will refresh it automatically on the next post-relay CAN scan."),
    }

  tier = parsed["longitudinal_tier"]
  tier_names = {
    1: tr("Tier 1 (Native E2E)"),
    2: tr("Tier 2 (UDS E2E)"),
    3: tr("Tier 3 (Stock ACC)"),
  }
  op_long_text = tr("Enabled") if parsed["openpilot_longitudinal_enabled"] else tr("Stock ACC")
  uds_text = tr("Silenced") if parsed["uds_radar_silenced"] else tr("Inactive")

  return {
    "status": "valid",
    "topology_id": parsed["topology_id"],
    "longitudinal_tier": tier,
    "badge_text": f"{parsed['topology_id']} · Tier {tier}",
    "headline": f"{tr('Topology')}: {parsed['topology_id']} — {tier_names[tier]}",
    "bus_map_line": (
      f"PT: {_format_bus(parsed['pt_bus'])}  |  " +
      f"CAM: {_format_bus(parsed['cam_bus'])}  |  " +
      f"Radar: {_format_bus(parsed['radar_bus'])}  |  " +
      f"BSM(0x30F): {_format_bus(parsed['bsm_bus'])}"
    ),
    "flags_line": f"{tr('OP Long')}: {op_long_text}  |  {tr('UDS Radar Silence')}: {uds_text}",
    "summary_text": parsed["summary_zh_tw"] or tr("Live post-relay topology detected."),
    "parsed": parsed,
  }


class TopologyDiagnosticCard(Widget):
  """Live CAN / Radar Topology Diagnostic Card reading AudiQ3DetectedTopology from Params."""

  CARD_PADDING = 28
  MIN_HEIGHT = 360

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_medium = gui_app.font(FontWeight.MEDIUM)
    self._font_normal = gui_app.font(FontWeight.NORMAL)
    self._summary_html = HtmlRenderer(
      text="",
      text_size={ElementType.P: 34},
      text_color=TEXT_SECONDARY,
    )
    self._last_raw: str | None = None
    self._diag: dict[str, Any] = format_topology_diagnostics(None)
    self.set_rect(rl.Rectangle(0, 0, 1200, self.MIN_HEIGHT))
    self.refresh()

  @property
  def diagnostics(self) -> dict[str, Any]:
    return self._diag

  @property
  def diagnostic_text(self) -> str:
    return "\n".join([
      self._diag["headline"],
      self._diag["bus_map_line"],
      self._diag["flags_line"],
      self._diag["summary_text"],
    ])

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    if parent_rect.width > 0 and self._rect.width != parent_rect.width:
      self._rect.width = parent_rect.width
      self._recalc_height()

  def refresh(self, raw: str | bytes | Mapping[str, Any] | None = None) -> dict[str, Any]:
    if raw is None:
      try:
        raw = self._params.get("AudiQ3DetectedTopology", return_default=True)
      except Exception:
        raw = ""
    raw_key = raw if isinstance(raw, str) else json.dumps(raw, sort_keys=True, ensure_ascii=False) if isinstance(raw, Mapping) else str(raw)
    if raw_key != self._last_raw or not self._diag:
      self._last_raw = raw_key
      self._diag = format_topology_diagnostics(raw)
      self._summary_html.parse_html_content(self._diag["summary_text"])
      self._recalc_height()
    return self._diag

  def _recalc_height(self) -> None:
    content_w = max(int(self._rect.width) - self.CARD_PADDING * 2, 300)
    summary_h = self._summary_html.get_total_height(content_w)
    self._rect.height = max(float(self.MIN_HEIGHT), 235.0 + summary_h + self.CARD_PADDING)

  def _badge_color(self) -> rl.Color:
    tier = self._diag.get("longitudinal_tier")
    if tier == 1:
      return BADGE_TIER_1
    if tier == 2:
      return BADGE_TIER_2
    if tier == 3:
      return BADGE_TIER_3
    return BADGE_UNKNOWN

  def _render(self, rect: rl.Rectangle) -> None:
    if not self.is_visible:
      return
    card_rect = rl.Rectangle(rect.x + 10, rect.y + 10, max(rect.width - 20, 100), max(rect.height - 20, 100))
    rl.draw_rectangle_rounded(card_rect, 0.08, 16, CARD_BG_COLOR)
    rl.draw_rectangle_rounded_lines_ex(card_rect, 0.08, 16, 3, CARD_BORDER_COLOR)

    x = card_rect.x + self.CARD_PADDING
    y = card_rect.y + 22
    w = card_rect.width - self.CARD_PADDING * 2

    # Header + tier badge
    title_text = tr("Audi Q3 / Harness & Full-Auto Settings")
    rl.draw_text_ex(self._font_bold, title_text, rl.Vector2(x, y), 44, 0, TEXT_PRIMARY)

    badge_text = self._diag["badge_text"]
    badge_size = measure_text_cached(self._font_bold, badge_text, 34)
    badge_w = badge_size.x + 36
    badge_h = 54
    badge_rect = rl.Rectangle(card_rect.x + card_rect.width - self.CARD_PADDING - badge_w, y - 4, badge_w, badge_h)
    rl.draw_rectangle_rounded(badge_rect, 0.5, 12, self._badge_color())
    rl.draw_text_ex(
      self._font_bold,
      badge_text,
      rl.Vector2(badge_rect.x + 18, badge_rect.y + (badge_h - badge_size.y) / 2),
      34,
      0,
      rl.WHITE,
    )

    y += 64
    rl.draw_text_ex(self._font_medium, self._diag["headline"], rl.Vector2(x, y), 36, 0, TEXT_PRIMARY)
    y += 48
    rl.draw_text_ex(self._font_normal, self._diag["bus_map_line"], rl.Vector2(x, y), 32, 0, TEXT_SECONDARY)
    y += 44
    rl.draw_text_ex(self._font_normal, self._diag["flags_line"], rl.Vector2(x, y), 32, 0, TEXT_MUTED)
    y += 48

    summary_h = self._summary_html.get_total_height(int(max(w, 200)))
    self._summary_html.render(rl.Rectangle(x, y, max(w, 200), summary_h))


def _safe_get_int(params: Params, key: str, default: int, valid_range: range) -> int:
  try:
    val = params.get(key, return_default=True)
    ival = int(val) if val is not None and str(val).strip() != "" else default
  except Exception:
    return default
  return ival if ival in valid_range else default


def _safe_get_bool(params: Params, key: str, default: bool) -> bool:
  try:
    val = params.get(key, return_default=True)
  except Exception:
    return default
  if val is None:
    return default
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes", "on")


def _safe_get_str(params: Params, key: str, default: str = "") -> str:
  try:
    val = params.get(key, return_default=True)
  except Exception:
    return default
  if val is None:
    return default
  if isinstance(val, bytes):
    return val.decode("utf-8", errors="ignore")
  return str(val)


class AudiQ3Layout(Widget):
  """Dedicated Raylib Settings panel for 2024 Audi Q3 (MQB) custom harness & full-auto features."""

  REFRESH_INTERVAL_S = 0.5

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params or Params()
    self._last_refresh_t = 0.0
    self._harness_mode_dialog: MultiOptionDialog | None = None
    self._car_selected_dialog: MultiOptionDialog | None = None

    self.topology_card = TopologyDiagnosticCard(self._params)

    # 1. AudiQ3HarnessMode (0..5 via MultiOptionDialog)
    self._harness_mode_item = button_item(
      lambda: tr("Custom Harness Mode"),
      lambda: tr("SELECT"),
      lambda: tr(DESCRIPTIONS["AudiQ3HarnessMode"]),
      callback=self._show_harness_mode_dialog,
      enabled=lambda: not ui_state.engaged,
    )
    self._harness_mode_item.action_item.set_value(self._current_harness_mode_label)

    # 2. ExperimentalMode (E2E Red/Green Light Stop & Go)
    self._experimental_toggle = toggle_item(
      lambda: tr("Full-Auto E2E Mode (Red/Green Light Stop & Go)"),
      description=lambda: tr(DESCRIPTIONS["ExperimentalMode"]),
      initial_state=_safe_get_bool(self._params, "ExperimentalMode", True),
      callback=lambda state: self._on_bool_toggle("ExperimentalMode", state),
    )

    # 3. VisionTurnSpeedControl
    self._vtsc_toggle = toggle_item(
      lambda: tr("Vision Curve Speed Control"),
      description=lambda: tr(DESCRIPTIONS["VisionTurnSpeedControl"]),
      initial_state=_safe_get_bool(self._params, "VisionTurnSpeedControl", True),
      callback=lambda state: self._on_bool_toggle("VisionTurnSpeedControl", state),
    )

    # 4. AudiQ3CurveProfile (0/1/2)
    self._curve_profile_item = multiple_button_item(
      lambda: tr("SUV Curve Deceleration Profile"),
      lambda: tr(DESCRIPTIONS["AudiQ3CurveProfile"]),
      buttons=[
        lambda: tr("Comfort 1.85"),
        lambda: tr("Standard 2.20"),
        lambda: tr("Sport 2.60"),
      ],
      button_width=260,
      callback=self._on_curve_profile_selected,
      selected_index=_safe_get_int(self._params, "AudiQ3CurveProfile", 0, range(3)),
    )

    # 5. AudiQ3LongitudinalPreview (0/1/2) — F20
    self._preview_profile_item = multiple_button_item(
      lambda: tr("Proactive Longitudinal Preview"),
      lambda: tr(DESCRIPTIONS["AudiQ3LongitudinalPreview"]),
      buttons=[
        lambda: tr("Early Comfort"),
        lambda: tr("Standard"),
        lambda: tr("Sport"),
      ],
      button_width=260,
      callback=self._on_preview_profile_selected,
      selected_index=_safe_get_int(self._params, "AudiQ3LongitudinalPreview", 0, range(3)),
    )

    # 6. AlwaysOnLateral (ALKA / MADS)
    self._alka_toggle = toggle_item(
      lambda: tr("Always-On Lateral (ALKA / MADS)"),
      description=lambda: tr(DESCRIPTIONS["AlwaysOnLateral"]),
      initial_state=_safe_get_bool(self._params, "AlwaysOnLateral", True),
      callback=lambda state: self._on_bool_toggle("AlwaysOnLateral", state),
    )

    # 7. AudiQ3TorqueController
    self._torque_toggle = toggle_item(
      lambda: tr("Audi Q3 Lateral Torque Controller"),
      description=lambda: tr(DESCRIPTIONS["AudiQ3TorqueController"]),
      initial_state=_safe_get_bool(self._params, "AudiQ3TorqueController", True),
      callback=lambda state: self._on_bool_toggle("AudiQ3TorqueController", state, needs_restart=True),
      enabled=lambda: not ui_state.engaged,
    )

    # 8. AudiQ3UdsRadarDisableOptIn
    self._uds_opt_in_toggle = toggle_item(
      lambda: tr("T1 Parked UDS Radar Silence (Experimental)"),
      description=lambda: tr(DESCRIPTIONS["AudiQ3UdsRadarDisableOptIn"]),
      initial_state=_safe_get_bool(self._params, "AudiQ3UdsRadarDisableOptIn", False),
      callback=lambda state: self._on_bool_toggle("AudiQ3UdsRadarDisableOptIn", state, needs_restart=True),
      enabled=lambda: not ui_state.engaged,
    )

    # 9. TurnByTurnEnabled — F18
    self._tbt_toggle = toggle_item(
      lambda: tr("Turn-by-Turn Navigation Assist"),
      description=lambda: tr(DESCRIPTIONS["TurnByTurnEnabled"]),
      initial_state=_safe_get_bool(self._params, "TurnByTurnEnabled", True),
      callback=lambda state: self._on_bool_toggle("TurnByTurnEnabled", state),
    )

    # 10. HighwayAutoOvertake — F19
    self._overtake_toggle = toggle_item(
      lambda: tr("Highway Auto Overtake"),
      description=lambda: tr(DESCRIPTIONS["HighwayAutoOvertake"]),
      initial_state=_safe_get_bool(self._params, "HighwayAutoOvertake", True),
      callback=lambda state: self._on_bool_toggle("HighwayAutoOvertake", state),
    )

    # 11. NudgelessLaneChange — F19
    self._nudgeless_toggle = toggle_item(
      lambda: tr("Nudgeless Auto Lane Change"),
      description=lambda: tr(DESCRIPTIONS["NudgelessLaneChange"]),
      initial_state=_safe_get_bool(self._params, "NudgelessLaneChange", True),
      callback=lambda state: self._on_bool_toggle("NudgelessLaneChange", state),
    )

    # 12. CarSelected (Force Car Recognition)
    self._car_selected_item = button_item(
      lambda: tr("Force Car Recognition"),
      lambda: tr("SELECT"),
      lambda: tr(DESCRIPTIONS["CarSelected"]),
      callback=self._show_car_selected_dialog,
      enabled=lambda: not ui_state.engaged,
    )
    self._car_selected_item.action_item.set_value(self._current_car_selected_label)

    self._bool_toggles = {
      "ExperimentalMode": self._experimental_toggle,
      "VisionTurnSpeedControl": self._vtsc_toggle,
      "AlwaysOnLateral": self._alka_toggle,
      "AudiQ3TorqueController": self._torque_toggle,
      "AudiQ3UdsRadarDisableOptIn": self._uds_opt_in_toggle,
      "TurnByTurnEnabled": self._tbt_toggle,
      "HighwayAutoOvertake": self._overtake_toggle,
      "NudgelessLaneChange": self._nudgeless_toggle,
    }

    self._scroller = Scroller(
      [
        self.topology_card,
        self._harness_mode_item,
        self._experimental_toggle,
        self._vtsc_toggle,
        self._curve_profile_item,
        self._preview_profile_item,
        self._alka_toggle,
        self._torque_toggle,
        self._uds_opt_in_toggle,
        self._tbt_toggle,
        self._overtake_toggle,
        self._nudgeless_toggle,
        self._car_selected_item,
      ],
      line_separator=True,
      spacing=0,
    )

    ui_state.add_offroad_transition_callback(self.refresh_from_params)

  def _current_harness_mode_label(self) -> str:
    mode = _safe_get_int(self._params, "AudiQ3HarnessMode", 0, range(6))
    return f"{mode}: {tr(HARNESS_MODE_SHORT[mode])}"

  def _current_car_selected_label(self) -> str:
    val = _safe_get_str(self._params, "CarSelected", "")
    return val if val else tr("Auto-Detect")

  def refresh_from_params(self) -> None:
    self.topology_card.refresh()
    for key, item in self._bool_toggles.items():
      default = key != "AudiQ3UdsRadarDisableOptIn"
      item.action_item.set_state(_safe_get_bool(self._params, key, default))
    self._curve_profile_item.action_item.set_selected_button(
      _safe_get_int(self._params, "AudiQ3CurveProfile", 0, range(3))
    )
    self._preview_profile_item.action_item.set_selected_button(
      _safe_get_int(self._params, "AudiQ3LongitudinalPreview", 0, range(3))
    )

  def set_harness_mode(self, mode: int) -> None:
    if mode not in range(6):
      raise ValueError(f"Invalid AudiQ3HarnessMode: {mode}")
    self._params.put("AudiQ3HarnessMode", int(mode), block=True)
    self._params.put_bool("OnroadCycleRequested", True, block=True)

  def set_car_selected(self, car_fingerprint: str) -> None:
    self._params.put("CarSelected", str(car_fingerprint), block=True)
    self._params.put_bool("OnroadCycleRequested", True, block=True)

  def _on_bool_toggle(self, key: str, state: bool, needs_restart: bool = False) -> None:
    self._params.put_bool(key, bool(state), block=True)
    if needs_restart:
      self._params.put_bool("OnroadCycleRequested", True, block=True)

  def _on_curve_profile_selected(self, idx: int) -> None:
    self._params.put("AudiQ3CurveProfile", int(idx), block=True)

  def _on_preview_profile_selected(self, idx: int) -> None:
    self._params.put("AudiQ3LongitudinalPreview", int(idx), block=True)

  def _show_harness_mode_dialog(self) -> None:
    current_mode = _safe_get_int(self._params, "AudiQ3HarnessMode", 0, range(6))
    label_to_mode = {tr(label): mode for mode, label in HARNESS_MODE_LABELS}
    options = list(label_to_mode.keys())
    current_label = next((lbl for lbl, m in label_to_mode.items() if m == current_mode), options[0])

    def on_result(result: DialogResult) -> None:
      if result == DialogResult.CONFIRM and self._harness_mode_dialog is not None:
        selected = self._harness_mode_dialog.selection
        if selected in label_to_mode:
          self.set_harness_mode(label_to_mode[selected])
          self.refresh_from_params()
      self._harness_mode_dialog = None

    self._harness_mode_dialog = MultiOptionDialog(
      tr("Select Custom Harness Mode"),
      options,
      current_label,
      callback=on_result,
    )
    gui_app.push_widget(self._harness_mode_dialog)

  def _show_car_selected_dialog(self) -> None:
    current_car = _safe_get_str(self._params, "CarSelected", "")
    label_to_val = {tr(label): val for val, label in CAR_SELECTED_OPTIONS}
    options = list(label_to_val.keys())
    current_label = next((lbl for lbl, v in label_to_val.items() if v == current_car), options[0])

    def on_result(result: DialogResult) -> None:
      if result == DialogResult.CONFIRM and self._car_selected_dialog is not None:
        selected = self._car_selected_dialog.selection
        if selected in label_to_val:
          self.set_car_selected(label_to_val[selected])
          self.refresh_from_params()
      self._car_selected_dialog = None

    self._car_selected_dialog = MultiOptionDialog(
      tr("Select Car Fingerprint"),
      options,
      current_label,
      callback=on_result,
    )
    gui_app.push_widget(self._car_selected_dialog)

  def _update_state(self) -> None:
    now = time.monotonic()
    if now - self._last_refresh_t >= self.REFRESH_INTERVAL_S:
      self._last_refresh_t = now
      self.topology_card.refresh()

  def show_event(self) -> None:
    super().show_event()
    self._scroller.show_event()
    self.refresh_from_params()

  def _render(self, rect: rl.Rectangle) -> None:
    self._scroller.render(rect)
