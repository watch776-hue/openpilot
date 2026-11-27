"""Unit tests for 2024 Audi Q3 (MQB) Milestone M3 (F9-F12, F17-F20)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest

from opendbc.car.structs import car
from opendbc.car.volkswagen.interface import CarInterface as VWCarInterface
from opendbc.car.volkswagen.values import CAR as VW_CAR
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.selfdrive.car.audi_q3_topology import AudiQ3TopologyProbe
from openpilot.selfdrive.car.car_events import CarEvents
from openpilot.selfdrive.controls.controlsd import compute_alka_lat_active
from openpilot.selfdrive.controls.lib.auto_overtake import AutoOvertakeController
from openpilot.selfdrive.controls.lib.curve_speed import compute_curve_target_speed
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState, long_control_state_trans
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.lib.proactive_longitudinal import (
  ProactiveLongitudinalController,
  compute_proactive_accel,
)
from openpilot.selfdrive.controls.lib.turn_by_turn import TurnByTurnController, compute_nav_plan
from openpilot.selfdrive.selfdrived.state import StateMachine

EventName = log.OnroadEvent.EventName
GearShifter = car.CarState.GearShifter
State = log.SelfdriveState.OpenpilotState


def _make_audi_q3_cp(op_long: bool = True):
  CP = VWCarInterface.get_non_essential_params(VW_CAR.AUDI_Q3_MK2)
  CP.openpilotLongitudinalControl = op_long
  CP.pcmCruise = not op_long
  CP.minEnableSpeed = -1.0
  return CP


def _make_sm(
  v_ego: float = 15.0,
  v_cruise_kph: float = 80.0,
  a_ego: float = 0.0,
  desired_accel: float = 0.5,
  should_stop: bool = False,
  lead_present: bool = False,
  lead_d_rel: float = 60.0,
  lead_v_lead: float = 15.0,
  curv_val: float = 0.0,
  roll: float = 0.0,
  adjacent_targets=(),
  stop_distance_m: float | None = None,
  long_state=LongCtrlState.pid,
  enabled: bool = True,
):
  model = log.ModelDataV2()
  model.action.desiredAcceleration = float(desired_accel)
  model.action.shouldStop = bool(should_stop)
  if abs(curv_val) > 0.0:
    n = 33
    model.position.t = [float(i) * 0.3 for i in range(n)]
    model.velocity.x = [float(v_ego)] * n
    model.orientationRate.z = [float(curv_val * max(v_ego, 1.0))] * n

  lead = log.RadarState.LeadData(
    dRel=float(lead_d_rel),
    vRel=float(lead_v_lead - v_ego),
    vLead=float(lead_v_lead),
    vLeadK=float(lead_v_lead),
    aLeadK=0.0,
    aLeadTau=1.5,
    present=bool(lead_present),
    modelProb=1.0 if lead_present else 0.0,
    radar=bool(lead_present),
  )
  radar = log.RadarState(leadOne=lead)

  cs = car.CarState(
    vEgo=float(v_ego),
    aEgo=float(a_ego),
    standstill=bool(v_ego < 0.05),
    vCruise=float(v_cruise_kph),
    gearShifter=GearShifter.drive,
  )
  cs.cruiseState.available = True
  cs.cruiseState.enabled = enabled

  ctrl = log.ControlsState(longControlState=long_state, forceDecel=False)
  sd = log.SelfdriveState(enabled=enabled, active=enabled, personality=log.LongitudinalPersonality.standard)
  vp = log.VehicleParameters(roll=float(roll))

  sm = {
    "carState": cs,
    "modelV2": model,
    "radarState": radar,
    "controlsState": ctrl,
    "selfdriveState": sd,
    "vehicleParameters": vp,
  }
  if adjacent_targets:
    sm["adjacentTargets"] = adjacent_targets
  if stop_distance_m is not None:
    sm["stopDistanceM"] = stop_distance_m
  return sm


class TestAudiQ3M3(unittest.TestCase):
  def setUp(self) -> None:
    self._tmpdir = tempfile.TemporaryDirectory()
    self.params = Params(self._tmpdir.name)

  def tearDown(self) -> None:
    self._tmpdir.cleanup()

  # ---- Params contract (PROJECT.md §3) ----
  def test_persistent_params_registered_without_development_only(self) -> None:
    expected_defaults = {
      "AlphaLongitudinalEnabled": True,
      "AudiQ3HarnessMode": 0,
      "AudiQ3DetectedTopology": "",
      "ExperimentalMode": True,
      "VisionTurnSpeedControl": True,
      "AudiQ3CurveProfile": 0,
      "AudiQ3LongitudinalPreview": 0,
      "AlwaysOnLateral": True,
      "AudiQ3TorqueController": True,
      "AudiQ3UdsRadarDisableOptIn": False,
      "TurnByTurnEnabled": True,
      "NavManeuverJson": "",
      "HighwayAutoOvertake": True,
      "NudgelessLaneChange": True,
      "CarSelected": "",
    }
    for key, expected in expected_defaults.items():
      self.params.check_key(key)
      self.assertEqual(self.params.get_default_value(key), expected, f"default mismatch for {key}")
      self.params.put(key, expected, block=True)

    # Release branch DEVELOPMENT_ONLY wipe must NOT erase any Audi Q3 param
    self.params.clear_all(ParamKeyFlag.DEVELOPMENT_ONLY)
    for key in expected_defaults:
      if expected_defaults[key] != "":
        self.assertIsNotNone(self.params.get(key), f"{key} was erased by DEVELOPMENT_ONLY clear_all")

  # ---- Post-relay topology probe (card.py / audi_q3_topology.py) ----
  def test_post_relay_topology_probe_persists_t2_json(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    probe = AudiQ3TopologyProbe(CP, self.params, probe_frames=5)
    t2_frames = [
      (0, [
        (0x0FD, b"\x00" * 8, 0),  # ESP_21 on Bus 0
        (0x120, b"\x00" * 8, 0),  # TSK_06 on Bus 0
        (0x126, b"\x00" * 8, 2),  # HCA_01 on Bus 2
        (0x122, b"\x00" * 8, 2),  # ACC_06 isolated on Bus 2
        (0x30F, b"\x00" * 8, 0),  # SWA_01 BSM on Bus 0
        (0x126, b"\x00" * 8, 128),  # TX echo must be ignored
      ])
    ]
    res = None
    for _ in range(5):
      res = probe.feed(t2_frames)
    self.assertIsNotNone(res)
    assert res is not None
    self.assertTrue(probe.done)
    self.assertEqual(res["topology_id"], "T2")
    self.assertEqual(res["longitudinal_tier"], 1)
    self.assertTrue(res["openpilot_longitudinal_enabled"])
    self.assertEqual(res["bsm_bus"], 0)

    stored_raw = self.params.get("AudiQ3DetectedTopology")
    stored = json.loads(stored_raw) if isinstance(stored_raw, str) else stored_raw
    self.assertEqual(stored["topology_id"], "T2")
    self.assertEqual(stored["bus_addrs"]["0"], [0x0FD, 0x120, 0x30F])
    self.assertEqual(stored["bus_addrs"]["2"], [0x122, 0x126])

  # ---- F9: E2E Red-Light Stop & ExperimentalMode ----
  def test_f9_experimental_mode_red_light_stop_and_chill_toggle(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    planner = LongitudinalPlanner(CP, init_v=15.0, params=self.params)

    # ExperimentalMode defaults ON -> E2E red-light deceleration & shouldStop respected
    sm_red = _make_sm(v_ego=12.0, v_cruise_kph=60.0, desired_accel=-1.6, should_stop=True)
    planner.update(sm_red)
    self.assertLess(planner.output_a_target, -1.0)
    self.assertTrue(planner.output_should_stop)

    # Chill mode (ExperimentalMode=False) -> ignores E2E red-light stop
    self.params.put_bool("ExperimentalMode", False, block=True)
    planner.update(sm_red)
    self.assertFalse(planner.output_should_stop)
    self.assertGreater(planner.output_a_target, -0.5)

  # ---- F10: Zero-Touch Green-Light Launch & Standstill Engagement ----
  def test_f10_green_light_launch_and_safety_inhibits(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    loc = LongControl(CP)

    cs = car.CarState(vEgo=0.0, standstill=True, brakePressed=False, doorOpen=False, seatbeltUnlatched=False)
    cs.cruiseState.standstill = False

    # Enter stopping at red light
    loc.update(True, cs, -1.0, True, (-3.5, 2.0))
    self.assertEqual(loc.long_control_state, LongCtrlState.stopping)

    # Inhibited by door open
    cs_door = car.CarState(vEgo=0.0, standstill=True, brakePressed=False, doorOpen=True)
    loc.update(True, cs_door, 1.0, False, (-3.5, 2.0))
    self.assertEqual(loc.long_control_state, LongCtrlState.stopping)

    # Inhibited by seatbelt unlatched
    cs_belt = car.CarState(vEgo=0.0, standstill=True, brakePressed=False, seatbeltUnlatched=True)
    loc.update(True, cs_belt, 1.0, False, (-3.5, 2.0))
    self.assertEqual(loc.long_control_state, LongCtrlState.stopping)

    # Inhibited by brake pressed
    cs_brake = car.CarState(vEgo=0.0, standstill=True, brakePressed=True)
    loc.update(True, cs_brake, 1.0, False, (-3.5, 2.0))
    self.assertEqual(loc.long_control_state, LongCtrlState.stopping)

    # Green light (shouldStop False) with no inhibit -> automatic transition stopping -> pid
    accel = loc.update(True, cs, 1.2, False, (-3.5, 2.0))
    self.assertEqual(loc.long_control_state, LongCtrlState.pid)
    self.assertGreater(accel, 0.5)

    # Verify legacy 5-arg signature still works
    self.assertEqual(long_control_state_trans(True, LongCtrlState.stopping, False, False, False), LongCtrlState.pid)

  def test_f10_standstill_engagement_on_brake(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    ce = CarEvents(CP)
    sm_machine = StateMachine()

    cs_prev = car.CarState(vEgo=0.0, standstill=True, brakePressed=True, gearShifter=GearShifter.drive)
    cs_prev.cruiseState.available = True
    cs_engage = car.CarState(vEgo=0.0, standstill=True, brakePressed=True, buttonEnable=True, gearShifter=GearShifter.drive)
    cs_engage.cruiseState.available = True
    cc = car.CarControl.new_message()

    events = ce.update(cs_engage, cs_prev, cc)
    self.assertNotIn(EventName.belowEngageSpeed, events.names)
    self.assertIn(EventName.preEnableStandstill, events.names)
    enabled, _ = sm_machine.update(events)
    self.assertTrue(enabled)
    self.assertEqual(sm_machine.state, State.preEnabled)

    # Release brake -> transitions preEnabled -> enabled (active)
    cs_rel = car.CarState(vEgo=0.0, standstill=True, brakePressed=False, gearShifter=GearShifter.drive)
    cs_rel.cruiseState.available = True
    events2 = ce.update(cs_rel, cs_engage, cc)
    enabled2, active2 = sm_machine.update(events2)
    self.assertTrue(enabled2)
    self.assertTrue(active2)
    self.assertEqual(sm_machine.state, State.enabled)

  # ---- F11: SUV Vision Curve Speed Control ----
  def test_f11_suv_curve_speed_profiles_roll_and_monotonicity(self) -> None:
    curvs_gentle = [0.004] * 10
    curvs_sharp = [0.015] * 10
    speeds = [22.0] * 10

    v_comfort = compute_curve_target_speed(curvs_sharp, speeds, 22.0, roll=0.0, profile=0)
    v_standard = compute_curve_target_speed(curvs_sharp, speeds, 22.0, roll=0.0, profile=1)
    v_sport = compute_curve_target_speed(curvs_sharp, speeds, 22.0, roll=0.0, profile=2)

    self.assertAlmostEqual(v_comfort, math.sqrt(1.85 / 0.015), places=3)
    self.assertAlmostEqual(v_standard, math.sqrt(2.20 / 0.015), places=3)
    self.assertAlmostEqual(v_sport, math.sqrt(2.60 / 0.015), places=3)
    self.assertLess(v_comfort, v_standard)
    self.assertLess(v_standard, v_sport)

    # Monotonic with curvature
    v_gentle = compute_curve_target_speed(curvs_gentle, speeds, 22.0, profile=0)
    self.assertGreater(v_gentle, v_comfort)

    # Road bank compensation (favorable bank > flat > adverse camber)
    v_banked = compute_curve_target_speed(curvs_sharp, speeds, 22.0, roll=0.05, profile=0)
    v_adverse = compute_curve_target_speed(curvs_sharp, speeds, 22.0, roll=-0.05, profile=0)
    self.assertGreater(v_banked, v_comfort)
    self.assertLess(v_adverse, v_comfort)

    # Planner integration
    CP = _make_audi_q3_cp(op_long=True)
    planner = LongitudinalPlanner(CP, init_v=22.0, params=self.params)
    sm_curve = _make_sm(v_ego=22.0, v_cruise_kph=90.0, desired_accel=0.5, curv_val=0.015)
    planner.update(sm_curve)
    self.assertLess(planner.v_target_curve, 12.0)
    self.assertLess(planner.output_a_target, -0.5)

  # ---- F12: Always-On Lateral (ALKA / MADS) ----
  def test_f12_alka_survives_brake_cancel_and_disengages_on_safety_faults(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    cs = car.CarState(vEgo=15.0, standstill=False, brakePressed=True, gearShifter=GearShifter.drive)
    cs.cruiseState.available = True
    cs.cruiseState.enabled = False

    # Survives brakePressed & pedalPressed / buttonCancel events
    cancel_evt = log.OnroadEvent.new_message(name=EventName.buttonCancel)
    pedal_evt = log.OnroadEvent.new_message(name=EventName.pedalPressed)
    self.assertTrue(compute_alka_lat_active(CP, cs, True, [cancel_evt, pedal_evt]))

    # Disabled when AlwaysOnLateral param is False
    self.assertFalse(compute_alka_lat_active(CP, cs, False, []))

    # Immediate disengage on stalk main-off
    cs_main_off = cs.as_reader().as_builder()
    cs_main_off.cruiseState.available = False
    self.assertFalse(compute_alka_lat_active(CP, cs_main_off, True, []))

    # Immediate disengage on reverse, door open, seatbelt unlatched, standstill
    for field, val in [
      ("gearShifter", GearShifter.reverse),
      ("doorOpen", True),
      ("seatbeltUnlatched", True),
      ("standstill", True),
      ("steerFaultTemporary", True),
    ]:
      cs_bad = cs.as_reader().as_builder()
      setattr(cs_bad, field, val)
      self.assertFalse(compute_alka_lat_active(CP, cs_bad, True, []), f"ALKA failed to disengage on {field}={val}")

  # ---- F17: Highway 100-130 km/h Automatic Braking ----
  def test_f17_highway_high_speed_automatic_braking(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    planner = LongitudinalPlanner(CP, init_v=33.3, params=self.params)  # 120 km/h
    # Sudden slow/stopped vehicle 35 m ahead at 120 km/h -> must brake hard toward -3.5 m/s^2
    for _ in range(10):
      sm = _make_sm(
        v_ego=33.3,
        v_cruise_kph=130.0,
        desired_accel=0.5,
        lead_present=True,
        lead_d_rel=35.0,
        lead_v_lead=0.0,
      )
      planner.update(sm)
    self.assertLessEqual(planner.output_a_target, -3.0)
    self.assertGreaterEqual(planner.output_a_target, -3.5)

  # ---- F18: Turn-by-Turn Navigation ----
  def test_f18_turn_by_turn_kinematic_decel_bsm_and_torque_advisory(self) -> None:
    # Highway exit ramp decel
    exit_plan = compute_nav_plan(
      {"maneuver_type": "exit_right", "distance_m": 80.0, "target_speed_mps": None, "road_name": "國道一號"},
      v_ego=27.8,
      right_blindspot=False,
    )
    self.assertLess(exit_plan.a_target_nav, -1.0)
    self.assertEqual(exit_plan.desire, "laneChangeRight")
    self.assertFalse(exit_plan.lane_change_blocked_by_bsm)
    self.assertFalse(exit_plan.torque_boundary_advisory)
    self.assertIn("右側出口", exit_plan.hud_text_zh_tw)

    # SWA_01 BSM blocks exit lane change
    exit_blocked = compute_nav_plan(
      {"maneuver_type": "exit_right", "distance_m": 80.0, "target_speed_mps": None, "road_name": "國道一號"},
      v_ego=27.8,
      right_blindspot=True,
    )
    self.assertEqual(exit_blocked.desire, "none")
    self.assertTrue(exit_blocked.lane_change_blocked_by_bsm)

    # Urban 90-deg turn sets torque_boundary_advisory and decelerates to ~5.5 m/s
    turn_plan = compute_nav_plan(
      {"maneuver_type": "turn_left", "distance_m": 25.0, "target_speed_mps": None, "road_name": "忠孝東路"},
      v_ego=14.0,
    )
    self.assertTrue(turn_plan.torque_boundary_advisory)
    self.assertEqual(turn_plan.desire, "turnLeft")
    self.assertLess(turn_plan.a_target_nav, -1.5)

    # Stateful TurnByTurnController reads Params immediately
    maneuver_json = json.dumps({"maneuver_type": "exit_left", "distance_m": 60.0, "target_speed_mps": 13.9, "road_name": "出口"})
    self.params.put("NavManeuverJson", maneuver_json, block=True)
    ctrl = TurnByTurnController(dt=0.05, params=self.params)
    r = ctrl.update(v_ego=25.0, left_blindspot=False)
    self.assertEqual(r.desire, "laneChangeLeft")

    self.params.put_bool("TurnByTurnEnabled", False, block=True)
    r_off = ctrl.update(v_ego=25.0, left_blindspot=False)
    self.assertEqual(r_off.desire, "none")
    self.assertEqual(r_off.a_target_nav, 0.0)

  # ---- F19: Highway Auto Overtake & Nudgeless Auto Lane Change ----
  def test_f19_nudgeless_lane_change_and_bsm_block(self) -> None:
    ctrl = AutoOvertakeController(dt=0.05, params=self.params)
    # 0.8s confirmation (16 ticks at 0.05s)
    res = None
    for _ in range(15):
      res = ctrl.update(v_ego=15.0, v_cruise=25.0, left_blinker=True, left_blindspot=False, left_lane_safe=True)
      self.assertEqual(res.state, "countdown")
      self.assertEqual(res.desire, "none")
    res = ctrl.update(v_ego=15.0, v_cruise=25.0, left_blinker=True, left_blindspot=False, left_lane_safe=True)
    self.assertEqual(res.state, "executing")
    self.assertEqual(res.desire, "laneChangeLeft")

    # SWA_01 blindspot immediately aborts
    res_bsm = ctrl.update(v_ego=15.0, v_cruise=25.0, left_blinker=True, left_blindspot=True, left_lane_safe=True)
    self.assertEqual(res_bsm.state, "blocked_bsm")
    self.assertEqual(res_bsm.desire, "none")
    self.assertTrue(res_bsm.blocked_by_bsm)
    self.assertTrue(len(res_bsm.warning_zh_tw) > 0)

  def test_f19_highway_auto_overtake_countdown_boost_and_dual_interlock(self) -> None:
    ctrl = AutoOvertakeController(dt=0.05, params=self.params)
    v_cruise = 105.0 * CV.KPH_TO_MS  # 29.17 m/s
    v_lead = 80.0 * CV.KPH_TO_MS     # 22.22 m/s (< v_cruise - 3.0)

    # 2.5s behind slow lead -> enters 1.5s countdown
    for _ in range(49):
      r = ctrl.update(v_ego=22.5, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=30.0)
      self.assertEqual(r.state, "idle")
    r_cd = ctrl.update(v_ego=22.5, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=30.0)
    self.assertEqual(r_cd.state, "countdown")
    self.assertAlmostEqual(r_cd.countdown_sec, 1.5, places=2)
    self.assertIn("自動超車", r_cd.hud_status_zh_tw)

    # Vision unsafe blocks countdown
    r_vis = ctrl.update(v_ego=22.5, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=30.0, left_lane_safe=False)
    self.assertEqual(r_vis.state, "blocked_lane")
    self.assertTrue(r_vis.blocked_by_vision)
    self.assertEqual(r_vis.desire, "none")

    # Re-enter countdown and complete 1.5s -> executing with passing boost
    r_cd2 = ctrl.update(v_ego=22.5, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=30.0, left_lane_safe=True)
    self.assertEqual(r_cd2.state, "countdown")
    r_exec = None
    for _ in range(30):
      r_exec = ctrl.update(v_ego=22.5, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=30.0, left_lane_safe=True)
    assert r_exec is not None
    self.assertEqual(r_exec.state, "executing")
    self.assertEqual(r_exec.desire, "laneChangeLeft")
    self.assertGreater(r_exec.overtake_accel_boost, 0.2)

    # Mid-execution BSM trigger immediately aborts!
    r_abort = ctrl.update(v_ego=23.0, v_cruise=v_cruise, has_lead=True, v_lead=v_lead, d_lead=28.0, left_blindspot=True)
    self.assertEqual(r_abort.state, "blocked_bsm")
    self.assertEqual(r_abort.desire, "none")
    self.assertEqual(r_abort.overtake_accel_boost, 0.0)

  def test_f19_desire_helper_nudgeless_integration(self) -> None:
    dh = DesireHelper(params=self.params)
    cs = car.CarState(vEgo=20.0, leftBlinker=True, leftBlindspot=False, steeringPressed=False)
    for _ in range(16):
      dh.update(cs, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh.desire, log.Desire.laneChangeLeft)

  # ---- F20: Proactive Cut-In Anticipation & Early Smooth Red-Light Deceleration ----
  def test_f20_cut_in_instant_throttle_clamp_and_early_red_light_coast(self) -> None:
    # Adjacent cut-in suppresses positive a_desired immediately
    res_cut = compute_proactive_accel(
      v_ego=25.0,
      a_desired=1.0,
      adjacent_targets=[{"d_rel": 25.0, "y_rel": 2.4, "v_rel": -3.0, "v_y_rel": -0.65}],
      preview_profile=0,
    )
    self.assertTrue(res_cut.cut_in_detected)
    self.assertIsNotNone(res_cut.cut_in_ttc_s)
    self.assertLessEqual(res_cut.a_max_clamp, 0.0)
    self.assertLessEqual(res_cut.a_target, -0.35)

    # Target drifting away does NOT trigger cut-in
    res_away = compute_proactive_accel(
      v_ego=25.0,
      a_desired=1.0,
      adjacent_targets=[{"d_rel": 25.0, "y_rel": 2.4, "v_rel": 0.0, "v_y_rel": 0.65}],
      preview_profile=0,
    )
    self.assertFalse(res_away.cut_in_detected)
    self.assertAlmostEqual(res_away.a_target, 1.0, places=3)

    # Distant red light at 105 m (60 km/h) triggers early coast in Comfort (0) but NOT Sport (2)
    res_comfort = compute_proactive_accel(v_ego=16.67, a_desired=0.3, stop_distance_m=105.0, preview_profile=0)
    res_sport = compute_proactive_accel(v_ego=16.67, a_desired=0.3, stop_distance_m=105.0, preview_profile=2)
    self.assertTrue(res_comfort.early_stop_active)
    self.assertLessEqual(res_comfort.a_target, -0.35)
    self.assertFalse(res_sport.early_stop_active)

    # Stateful hold prevents throttle flicker after cut-in drops for 1 frame
    ctrl = ProactiveLongitudinalController(dt=0.05, params=self.params)
    ctrl.update(25.0, 1.0, adjacent_targets=[{"d_rel": 25.0, "y_rel": 2.4, "v_rel": -2.0, "v_y_rel": -0.6}])
    res_hold = ctrl.update(25.0, 1.0, adjacent_targets=[])
    self.assertLessEqual(res_hold.a_max_clamp, 0.0)
    self.assertLessEqual(res_hold.a_target, 0.0)

    # Planner integration with cut-in
    CP = _make_audi_q3_cp(op_long=True)
    planner = LongitudinalPlanner(CP, init_v=25.0, params=self.params)
    sm_cut = _make_sm(
      v_ego=25.0,
      v_cruise_kph=110.0,
      desired_accel=0.9,
      adjacent_targets=[{"d_rel": 22.0, "y_rel": 2.2, "v_rel": -3.0, "v_y_rel": -0.7}],
    )
    planner.update(sm_cut)
    self.assertLessEqual(planner.output_a_target, -0.35)


if __name__ == "__main__":
  unittest.main()
