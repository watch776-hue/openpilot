from __future__ import annotations

import json
import os
import tempfile
import unittest

import raylib_nb as rl

from opendbc.car.structs import car
from opendbc.car.volkswagen.harness import classify_mqb_harness
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.auto_overtake import OvertakePlanResult
from openpilot.selfdrive.controls.lib.proactive_longitudinal import compute_proactive_accel
from openpilot.selfdrive.controls.lib.turn_by_turn import compute_nav_plan
from openpilot.selfdrive.ui.layouts.settings.audi_q3 import (
  AudiQ3Layout,
  TopologyDiagnosticCard,
  format_topology_diagnostics,
  parse_detected_topology,
)
from openpilot.selfdrive.ui.layouts.settings.developer import DeveloperLayout
from openpilot.selfdrive.ui.layouts.settings.settings import PanelType, SettingsLayout
from openpilot.selfdrive.ui.onroad.audi_q3_hud import AudiQ3OnroadHud, AutoOvertakeHudIndicator
from openpilot.selfdrive.ui.onroad.hud_renderer import HudRenderer
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import multilang, tr


def _ensure_headless_window() -> None:
  if not rl.is_window_ready():
    os.environ.setdefault("RAYLIB_BACKEND", "headless")
    gui_app.init_window("Audi Q3 UI Unit Test")


class TestAudiQ3UI(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    _ensure_headless_window()

  def setUp(self) -> None:
    self._tmpdir = tempfile.TemporaryDirectory()
    self._params = Params(self._tmpdir.name)
    self._orig_lang = multilang.language

  def tearDown(self) -> None:
    if multilang.language != self._orig_lang:
      multilang._language = self._orig_lang
      multilang.setup()
    self._tmpdir.cleanup()

  def test_parse_and_format_topology_empty_malformed_and_valid(self) -> None:
    self.assertIsNone(parse_detected_topology(""))
    self.assertIsNone(parse_detected_topology(None))
    self.assertIsNone(parse_detected_topology("{not valid json"))
    self.assertIsNone(parse_detected_topology(json.dumps({"topology_id": "T99", "pt_bus": 0, "cam_bus": 2, "longitudinal_tier": 1})))

    empty_diag = format_topology_diagnostics("")
    self.assertEqual(empty_diag["status"], "empty")
    self.assertIn("PT:", empty_diag["bus_map_line"])

    bad_diag = format_topology_diagnostics("{corrupt")
    self.assertEqual(bad_diag["status"], "malformed")
    self.assertEqual(bad_diag["topology_id"], "ERR")

    topo = classify_mqb_harness({0: [0x09F, 0x0FD, 0x120, 0x12B], 1: [], 2: [0x117, 0x122, 0x126, 0x12E, 0x30C, 0x30F]})
    valid_diag = format_topology_diagnostics(topo.to_detected_topology_json())
    self.assertEqual(valid_diag["status"], "valid")
    self.assertEqual(valid_diag["topology_id"], "T2")
    self.assertEqual(valid_diag["longitudinal_tier"], 1)
    self.assertIn("PT: Bus 0", valid_diag["bus_map_line"])
    self.assertIn("CAM: Bus 2", valid_diag["bus_map_line"])
    self.assertIn("Radar: Bus 2", valid_diag["bus_map_line"])
    self.assertIn("BSM(0x30F): Bus 2", valid_diag["bus_map_line"])
    self.assertIn("T2", valid_diag["summary_text"])

  def test_audi_q3_layout_controls_and_headless_render(self) -> None:
    topo = classify_mqb_harness({0: [0x09F, 0x0FD, 0x120, 0x12B], 1: [0x117, 0x122], 2: [0x126, 0x30F]})
    self._params.put("AudiQ3DetectedTopology", topo.to_detected_topology_json(), block=True)

    layout = AudiQ3Layout(params=self._params)
    self.assertEqual(layout.topology_card.diagnostics["topology_id"], "T3")
    self._params.put("AudiQ3StartupDiagnostics", {"phase": "waiting_can", "started": "2026-01-01T12:00:00+00:00"}, block=True)
    layout.refresh_from_params()
    self.assertEqual(layout.startup_card.diagnostics["headline"], tr("Waiting for the first CAN message"))
    self._params.put("AudiQ3StartupDiagnostics", {"phase": "complete", "master": True, "passive": True, "vehicle": "MOCK",
                     "unknown": True, "bus_ids": {"0": 3}, "radar": [], "bsm": [0], "safety": ["noOutput"]}, block=True)
    layout.refresh_from_params()
    self.assertEqual(layout.startup_card.diagnostics["badge_text"], "Dashcam Mode")
    self.assertIn("noOutput", layout.startup_card.diagnostic_text)

    self.assertFalse(hasattr(layout, "set_harness_mode"))
    self.assertFalse(hasattr(layout, "set_car_selected"))
    self.assertNotIn("AlwaysOnLateral", layout._bool_toggles)
    self.assertNotIn("AudiQ3UdsRadarDisableOptIn", layout._bool_toggles)

    layout._on_curve_profile_selected(1)
    self.assertEqual(self._params.get("AudiQ3CurveProfile", return_default=True), 1)

    layout._on_preview_profile_selected(2)
    self.assertEqual(self._params.get("AudiQ3LongitudinalPreview", return_default=True), 2)

    bool_keys = (
      "ExperimentalMode",
      "VisionTurnSpeedControl",
      "AudiQ3TorqueController",
      "TurnByTurnEnabled",
      "HighwayAutoOvertake",
      "NudgelessLaneChange",
    )
    for key in bool_keys:
      layout._on_bool_toggle(key, False)
      self.assertFalse(self._params.get_bool(key), f"{key} should be False")
      layout._on_bool_toggle(key, True)
      self.assertTrue(self._params.get_bool(key), f"{key} should be True")

    # Render headlessly without error
    rl.begin_drawing()
    rl.clear_background(rl.BLACK)
    layout.show_event()
    layout.render(rl.Rectangle(0, 0, 1600, 1000))
    rl.end_drawing()

    # Malformed topology update must render gracefully
    self._params.put("AudiQ3DetectedTopology", "not-json", block=True)
    card = TopologyDiagnosticCard(params=self._params)
    self.assertEqual(card.diagnostics["status"], "malformed")
    rl.begin_drawing()
    card.render(rl.Rectangle(0, 0, 1400, 400))
    rl.end_drawing()

  def test_settings_layout_includes_audi_q3_panel(self) -> None:
    settings = SettingsLayout()
    self.assertIn(PanelType.AUDI_Q3, settings._panels)
    self.assertIsInstance(settings._panels[PanelType.AUDI_Q3].instance, AudiQ3Layout)
    settings.set_current_panel(PanelType.AUDI_Q3)
    rl.begin_drawing()
    rl.clear_background(rl.BLACK)
    settings.render(rl.Rectangle(0, 0, 2160, 1080))
    rl.end_drawing()

  def test_developer_layout_does_not_wipe_alpha_longitudinal(self) -> None:
    dev = DeveloperLayout()
    dev._params = self._params
    self._params.put_bool("AlphaLongitudinalEnabled", True, block=True)
    orig_cp = ui_state.CP
    try:
      cp = car.CarParams.new_message()
      cp.alphaLongitudinalAvailable = False
      ui_state.CP = cp
      dev._is_release = True
      dev._update_toggles()
      self.assertTrue(self._params.get_bool("AlphaLongitudinalEnabled"))
    finally:
      ui_state.CP = orig_cp

  def test_onroad_hud_f18_f19_f20_headless_render_and_zh_tw(self) -> None:
    multilang._language = "zh-CHT"
    multilang.setup()
    self.assertEqual(tr("Audi Q3 / Harness & Full-Auto Settings"), "Audi Q3 / 線束與全自動設定")
    self.assertEqual(tr("Turn-by-Turn Nav"), "導航輔助")
    self.assertEqual(tr("Highway Auto Overtake"), "高速公路自動超車")
    self.assertEqual(tr("Cut-in Anticipation Decel"), "切入預判減速")
    self.assertEqual(tr("Early Red-Light Deceleration"), "遠距紅燈提早減速")

    maneuver = {
      "maneuver_type": "turn_right",
      "distance_m": 60.0,
      "target_speed_mps": 5.5,
      "road_name": "國道一號出口匝道",
    }
    self._params.put_bool("TurnByTurnEnabled", True, block=True)
    self._params.put("NavManeuverJson", json.dumps(maneuver, ensure_ascii=False), block=True)

    hud = AudiQ3OnroadHud(params=self._params)
    nav_plan = hud.turn_by_turn_card.refresh_from_params(v_ego=18.0, right_blindspot=True)
    self.assertIsNotNone(nav_plan)
    self.assertTrue(nav_plan.torque_boundary_advisory)

    overtake_res = OvertakePlanResult(
      state="blocked_bsm",
      desire="none",
      overtake_accel_boost=0.0,
      countdown_sec=0.0,
      blocked_by_bsm=True,
      blocked_by_vision=False,
      warning_zh_tw="左後方盲點偵測到來車，禁止自動超車",
      hud_status_zh_tw="盲點有車・暫緩超車",
    )
    hud.overtake_indicator.set_overtake_result(overtake_res, left_blindspot=True)
    self.assertIsNotNone(hud.overtake_indicator.active_banner())

    proactive_res = compute_proactive_accel(
      v_ego=25.0,
      a_desired=0.6,
      adjacent_targets=[{"d_rel": 22.0, "y_rel": 2.3, "v_rel": -2.0, "v_y_rel": -0.6}],
      stop_distance_m=95.0,
      preview_profile=0,
    )
    self.assertTrue(proactive_res.cut_in_detected)
    hud.proactive_indicator.set_proactive_result(proactive_res)
    self.assertIsNotNone(hud.proactive_indicator.active_banner())

    hud_renderer = HudRenderer()
    hud_renderer.audi_q3_hud.turn_by_turn_card.set_nav_state(maneuver, compute_nav_plan(maneuver, 18.0))
    hud_renderer.audi_q3_hud.overtake_indicator.set_overtake_result(overtake_res)
    hud_renderer.audi_q3_hud.proactive_indicator.set_proactive_result(proactive_res)

    rl.begin_drawing()
    rl.clear_background(rl.BLACK)
    hud.render(rl.Rectangle(0, 0, 2160, 1080))
    hud_renderer.render(rl.Rectangle(0, 0, 2160, 1080))
    rl.end_drawing()

  def test_b2_live_auto_overtake_hud_radar_state_present(self) -> None:
    self._params.put_bool("HighwayAutoOvertake", True, block=True)
    orig_sm = ui_state.sm
    orig_started = ui_state.started
    orig_started_frame = ui_state._started_frame
    try:
      live_sm = messaging.SubMaster(["carState", "radarState", "selfdriveState", "modelV2"])
      cs_msg = messaging.new_message("carState")
      cs_msg.carState.vEgo = 26.0
      cs_msg.carState.vCruise = 110.0

      radar_msg = messaging.new_message("radarState")
      radar_msg.radarState.leadOne.present = True
      radar_msg.radarState.leadOne.vLead = 20.0
      radar_msg.radarState.leadOne.dRel = 35.0

      sd_msg = messaging.new_message("selfdriveState")
      sd_msg.selfdriveState.enabled = True

      ui_state.sm = live_sm
      ui_state.started = True
      ui_state._started_frame = -1
      live_sm.update_msgs(1.0, [cs_msg.as_reader(), radar_msg.as_reader(), sd_msg.as_reader()])

      self.assertTrue(ui_state.received_since_started("carState"))
      self.assertTrue(ui_state.received_since_started("radarState"))
      self.assertTrue(ui_state.engaged)

      indicator = AutoOvertakeHudIndicator(params=self._params)
      seen_states: list[str] = []
      for _ in range(85):
        indicator._update_state()
        self.assertIsNotNone(indicator.overtake_result, "overtake_result stayed None on live radarState")
        assert indicator.overtake_result is not None
        seen_states.append(indicator.overtake_result.state)

      self.assertIn("countdown", seen_states)
      self.assertIn("executing", seen_states)
      assert indicator.overtake_result is not None
      self.assertEqual(indicator.overtake_result.state, "executing")
      self.assertEqual(indicator.overtake_result.desire, "laneChangeLeft")
      self.assertIsNotNone(indicator.active_banner())

      rl.begin_drawing()
      rl.clear_background(rl.BLACK)
      indicator.render(rl.Rectangle(55, 275, 620, 94))
      rl.end_drawing()
    finally:
      ui_state.sm = orig_sm
      ui_state.started = orig_started
      ui_state._started_frame = orig_started_frame

  def test_cross_verify_live_nav_instruction_and_proactive_hud(self) -> None:
    from openpilot.selfdrive.ui.onroad.audi_q3_hud import ProactiveLongitudinalHudIndicator, TurnByTurnHudCard

    self._params.put("NavManeuverJson", "", block=True)
    self._params.put_bool("TurnByTurnEnabled", True, block=True)
    self._params.put_bool("ExperimentalMode", True, block=True)

    orig_sm = ui_state.sm
    orig_started = ui_state.started
    orig_started_frame = ui_state._started_frame
    orig_cp = ui_state.CP
    orig_has_long = ui_state.has_longitudinal_control
    try:
      live_sm = messaging.SubMaster(["carState", "radarState", "selfdriveState", "modelV2", "navInstruction"])
      cs_msg = messaging.new_message("carState")
      cs_msg.carState.vEgo = 16.67
      cs_msg.carState.aEgo = 0.2

      md_msg = messaging.new_message("modelV2")
      md_msg.modelV2.position.x = [0.0, 20.0, 45.0, 75.0, 95.0]
      md_msg.modelV2.velocity.x = [16.67, 13.0, 8.0, 2.0, 0.0]
      md_msg.modelV2.position.t = [0.0, 1.5, 3.5, 6.0, 8.5]

      nav_msg = messaging.new_message("navInstruction", valid=True)
      nav_msg.navInstruction.maneuverType = "off ramp"
      nav_msg.navInstruction.maneuverModifier = "right"
      nav_msg.navInstruction.maneuverDistance = 150.0
      nav_msg.navInstruction.maneuverPrimaryText = "林口交流道"

      cp_msg = messaging.new_message("carParams")
      cp_msg.carParams.openpilotLongitudinalControl = True

      ui_state.sm = live_sm
      ui_state.started = True
      ui_state._started_frame = -1
      ui_state.CP = cp_msg.carParams.as_reader()
      ui_state.has_longitudinal_control = True
      live_sm.update_msgs(1.0, [cs_msg.as_reader(), md_msg.as_reader(), nav_msg.as_reader()])

      nav_card = TurnByTurnHudCard(params=self._params)
      nav_card._update_state()
      self.assertIsNotNone(nav_card.nav_plan)
      assert nav_card.nav_plan is not None
      self.assertIn("右側出口", nav_card.nav_plan.hud_text_zh_tw)

      proactive_hud = ProactiveLongitudinalHudIndicator(params=self._params)
      proactive_hud._update_state()
      self.assertIsNotNone(proactive_hud.proactive_result)
      assert proactive_hud.proactive_result is not None
      self.assertTrue(proactive_hud.proactive_result.early_stop_active)
      banner = proactive_hud.active_banner()
      self.assertIsNotNone(banner)
      assert banner is not None
      self.assertIn("紅燈", banner[1])
    finally:
      ui_state.sm = orig_sm
      ui_state.started = orig_started
      ui_state._started_frame = orig_started_frame
      ui_state.CP = orig_cp
      ui_state.has_longitudinal_control = orig_has_long


if __name__ == "__main__":
  unittest.main()
