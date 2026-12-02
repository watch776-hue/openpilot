"""Unit tests for 2024 Audi Q3 (MQB) Milestone M3 (F9-F12, F17-F20)."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.car.structs import car
from opendbc.car.volkswagen.interface import CarInterface as VWCarInterface
from opendbc.car.volkswagen.values import CAR as VW_CAR
from openpilot.cereal import log, messaging
from openpilot.common.constants import CV
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.selfdrive.car.audi_q3_topology import AudiQ3TopologyProbe
from openpilot.selfdrive.car.car_events import CarEvents
from openpilot.selfdrive.car.card import Car, TOPOLOGY_PROBE_SETTLE_FRAMES
from openpilot.selfdrive.controls.controlsd import Controls, TIER3_GRA_MIN_SPEED_MS, q3_lateral_allowed
from openpilot.selfdrive.controls.lib.auto_overtake import AutoOvertakeController, evaluate_vision_lane_clearance
from openpilot.selfdrive.controls.lib.curve_speed import compute_curve_target_speed
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.modeld.modeld import extract_desire_inputs
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState, long_control_state_trans
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.lib.proactive_longitudinal import (
  ProactiveLongitudinalController,
  compute_proactive_accel,
)
from openpilot.selfdrive.controls.lib.turn_by_turn import TurnByTurnController, compute_nav_plan
from openpilot.selfdrive.selfdrived.events import Events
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
  model.roadEdges = [log.XYZTData(y=[-5.8, -5.8]), log.XYZTData(y=[5.8, 5.8])]
  model.laneLines = [
    log.XYZTData(y=[-5.4, -5.4]),
    log.XYZTData(y=[-1.8, -1.8]),
    log.XYZTData(y=[1.8, 1.8]),
    log.XYZTData(y=[5.4, 5.4]),
  ]
  model.laneLineProbs = [0.9, 0.9, 0.9, 0.9]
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
    canValid=True,
    blindspotDataFresh=True,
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
  def test_q3_lateral_requires_engagement_and_yields_to_brake_cancel(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    cs = car.CarState(vEgo=15.0, standstill=False, brakePressed=True, gearShifter=GearShifter.drive)
    cs.cruiseState.available = True
    cs.cruiseState.enabled = False

    # Brake and cancellation each veto steering, even before the state update arrives.
    cancel_evt = log.OnroadEvent.new_message(name=EventName.buttonCancel)
    pedal_evt = log.OnroadEvent.new_message(name=EventName.pedalPressed)
    self.assertFalse(q3_lateral_allowed(CP, cs, True, []))
    cs.brakePressed = False
    self.assertTrue(q3_lateral_allowed(CP, cs, True, []))
    for event in (cancel_evt, pedal_evt):
      self.assertFalse(q3_lateral_allowed(CP, cs, True, [event]))

    # Releasing the brake cannot reactivate a disengaged state machine.
    self.assertFalse(q3_lateral_allowed(CP, cs, False, []))

    # Immediate disengage on stalk main-off
    cs_main_off = cs.as_reader().as_builder()
    cs_main_off.cruiseState.available = False
    self.assertFalse(q3_lateral_allowed(CP, cs_main_off, True, []))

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
      self.assertFalse(q3_lateral_allowed(CP, cs_bad, True, []), f"ALKA failed to disengage on {field}={val}")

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

  # ---- M3 Iteration-2 Regression Tests (Fixes 1-7) ----
  def test_fix1_desire_helper_auto_overtake_driver_abort_and_no_relatch(self) -> None:
    def _drive_into_auto_overtake(dh: DesireHelper) -> None:
      cs = car.CarState(vEgo=25.0, vCruise=108.0, gearShifter=GearShifter.drive)
      for _ in range(80):
        dh.update(cs, lateral_active=True, lane_change_prob=0.5, v_cruise=30.0, has_lead=True, v_lead=22.0, d_lead=40.0)
      self.assertEqual(dh.desire, log.Desire.laneChangeLeft)
      self.assertEqual(dh.lane_change_state, log.LaneChangeState.laneChangeStarting)

    # Abort under ALKA (lateral_active=True) on brakePressed, steeringPressed, and opposite blinker
    for abort_field in ("brakePressed", "steeringPressed", "rightBlinker"):
      dh = DesireHelper(params=self.params)
      _drive_into_auto_overtake(dh)
      cs_abort = car.CarState(vEgo=25.0, vCruise=108.0, gearShifter=GearShifter.drive)
      setattr(cs_abort, abort_field, True)
      dh.update(cs_abort, lateral_active=True, lane_change_prob=0.5, v_cruise=30.0, has_lead=True, v_lead=22.0, d_lead=40.0)
      self.assertEqual(dh.desire, log.Desire.none, f"DesireHelper did not clear desire on {abort_field}")
      self.assertEqual(dh.lane_change_state, log.LaneChangeState.off, f"lane_change_state did not reset on {abort_field}")
      self.assertEqual(dh.lane_change_direction, log.LaneChangeDirection.none)

    # Completion via lane_change_prob < 0.02 MUST NOT re-latch within the same executing window
    dh = DesireHelper(params=self.params)
    _drive_into_auto_overtake(dh)
    cs_ok = car.CarState(vEgo=25.0, vCruise=108.0, gearShifter=GearShifter.drive)
    for _ in range(11):  # 0.55s >= LANE_CHANGE_START_TIME (0.5s)
      dh.update(cs_ok, lateral_active=True, lane_change_prob=0.5, v_cruise=30.0, has_lead=True, v_lead=22.0, d_lead=40.0)
    self.assertEqual(dh.desire, log.Desire.laneChangeLeft)

    # Lane change finishes while overtake controller is still inside its 4.5s executing window
    dh.update(cs_ok, lateral_active=True, lane_change_prob=0.01, v_cruise=30.0, has_lead=True, v_lead=22.0, d_lead=40.0)
    assert dh.last_overtake_plan is not None
    self.assertEqual(dh.last_overtake_plan.state, "executing")
    self.assertEqual(dh.desire, log.Desire.none)
    self.assertEqual(dh.lane_change_state, log.LaneChangeState.off)

    # Subsequent frame in same executing window MUST stay off (no re-latch)
    dh.update(cs_ok, lateral_active=True, lane_change_prob=0.5, v_cruise=30.0, has_lead=True, v_lead=22.0, d_lead=40.0)
    self.assertEqual(dh.desire, log.Desire.none)
    self.assertEqual(dh.lane_change_state, log.LaneChangeState.off)

  def test_q3_lateral_rejects_faults_initialization_and_driver_disengagement(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    cs = car.CarState(vEgo=18.0, standstill=False, brakePressed=True, gearShifter=GearShifter.drive)
    cs.cruiseState.available = True
    cs.cruiseState.enabled = False

    ev = Events()
    cs.brakePressed = False
    self.assertTrue(q3_lateral_allowed(CP, cs, True, []))
    for ok_event in (EventName.buttonCancel, EventName.pedalPressed):
      ev.clear()
      ev.add(ok_event)
      self.assertFalse(q3_lateral_allowed(CP, cs, True, ev.to_msg()), str(ok_event))

    # Critical faults, init, and ALKA_DISENGAGE_EVENTS (as real Cap'n Proto OnroadEvent messages) MUST return False
    for bad_event in (
      EventName.processNotRunning,
      EventName.commIssue,
      EventName.calibrationInvalid,
      EventName.selfdriveInitializing,
      EventName.accFaulted,
      EventName.overheat,
      EventName.doorOpen,
    ):
      ev.clear()
      ev.add(bad_event)
      self.assertFalse(q3_lateral_allowed(CP, cs, True, ev.to_msg()), f"ALKA failed to disengage on {bad_event}")

  def test_fix3_overtake_accel_boost_never_weakens_braking_during_lane_change(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    planner = LongitudinalPlanner(CP, init_v=25.0, params=self.params)

    # Drive 85 frames behind slow lead so overtake_plan enters "executing" with boost > 0
    for _ in range(85):
      sm = _make_sm(
        v_ego=25.0,
        v_cruise_kph=108.0,
        desired_accel=0.2,
        lead_present=True,
        lead_d_rel=40.0,
        lead_v_lead=22.0,
      )
      planner.update(sm)
    self.assertEqual(planner.overtake_plan.state, "executing")
    self.assertGreater(planner.overtake_plan.overtake_accel_boost, 0.2)

    # Emergency braking (-3.5 m/s^2) during laneChangeStarting MUST preserve full -3.5 m/s^2
    sm_eb = _make_sm(
      v_ego=25.0,
      v_cruise_kph=108.0,
      desired_accel=-3.5,
      lead_present=True,
      lead_d_rel=40.0,
      lead_v_lead=22.0,
    )
    sm_eb["modelV2"].meta.laneChangeState = log.LaneChangeState.laneChangeStarting
    planner.update(sm_eb)
    self.assertLessEqual(planner.output_a_target, -3.5 + 1e-6)

    # Curve deceleration during laneChangeStarting MUST NOT be weakened by boost
    planner_curve = LongitudinalPlanner(CP, init_v=25.0, params=self.params)
    for _ in range(85):
      planner_curve.update(_make_sm(v_ego=25.0, v_cruise_kph=108.0, desired_accel=0.2, lead_present=True, lead_d_rel=40.0, lead_v_lead=22.0))
    sm_curve = _make_sm(v_ego=25.0, v_cruise_kph=108.0, desired_accel=0.5, curv_val=0.015, lead_present=False)
    sm_curve["modelV2"].meta.laneChangeState = log.LaneChangeState.laneChangeStarting
    planner_curve.update(sm_curve)
    self.assertLess(planner_curve.output_a_target, -0.5)

    # Clear acceleration (lead cleared, no curve/nav/proactive braking) STILL receives passing boost
    planner_clear = LongitudinalPlanner(CP, init_v=25.0, params=self.params)
    for _ in range(85):
      planner_clear.update(_make_sm(v_ego=25.0, v_cruise_kph=108.0, desired_accel=0.2, lead_present=True, lead_d_rel=55.0, lead_v_lead=24.0))
    self.assertEqual(planner_clear.overtake_plan.state, "executing")
    sm_clear = _make_sm(v_ego=25.0, v_cruise_kph=108.0, desired_accel=0.2, lead_present=False)
    sm_clear["modelV2"].meta.laneChangeState = log.LaneChangeState.laneChangeStarting
    for _ in range(5):
      planner_clear.update(sm_clear)
    self.assertGreater(planner_clear.output_a_target, 0.35)

  def test_fix4_evaluate_vision_lane_clearance_fail_closed(self) -> None:
    def _mk_model(left_edge, left_lane, probs):
      return SimpleNamespace(
        roadEdges=[SimpleNamespace(y=left_edge), SimpleNamespace(y=[5.0, 5.0])],
        laneLines=[
          SimpleNamespace(y=[-5.0, -5.0]),
          SimpleNamespace(y=left_lane),
          SimpleNamespace(y=[1.8, 1.8]),
          SimpleNamespace(y=[5.0, 5.0]),
        ],
        laneLineProbs=probs,
      )

    # NaN / Inf in roadEdges or laneLines -> fail-closed (False)
    self.assertFalse(evaluate_vision_lane_clearance(_mk_model([float("nan")], [-1.8], [0.9, 0.9, 0.9, 0.9]), "left"))
    self.assertFalse(evaluate_vision_lane_clearance(_mk_model([-5.0], [float("inf")], [0.9, 0.9, 0.9, 0.9]), "left"))

    # NaN in outer laneLineProbs when clearance < 3.4 m -> fail-closed (False)
    self.assertFalse(evaluate_vision_lane_clearance(_mk_model([-4.5], [-1.8], [float("nan"), 0.9, 0.9, 0.9]), "left"))

    # NumPy arrays with 0.2 m barrier clearance -> fail-closed (False); wide 4.0 m clearance -> True
    self.assertFalse(evaluate_vision_lane_clearance(
      _mk_model(np.array([-2.0, -2.0]), np.array([-1.8, -1.8]), np.array([0.9, 0.9, 0.9, 0.9])), "left"
    ))
    self.assertTrue(evaluate_vision_lane_clearance(
      _mk_model(np.array([-5.8, -5.8]), np.array([-1.8, -1.8]), np.array([0.9, 0.9, 0.9, 0.9])), "left"
    ))

    # Malformed model_v2 raising exception -> fail-closed (False); model_v2=None -> True
    bad_model = SimpleNamespace(roadEdges=[object(), object()], laneLines=[object()] * 4, laneLineProbs=[0.9] * 4)
    self.assertFalse(evaluate_vision_lane_clearance(bad_model, "left"))
    self.assertTrue(evaluate_vision_lane_clearance(None, "left"))

  def test_fix5_card_post_relay_settle_gate_prevents_t1_misclassification(self) -> None:
    CP = _make_audi_q3_cp(op_long=True)
    probe = AudiQ3TopologyProbe(CP, self.params, probe_frames=5)

    class _FakeSM:
      def __init__(self) -> None:
        self.seen = {"pandaStates": False}
        self._data: dict[str, list] = {"pandaStates": []}

      def __getitem__(self, k: str):
        return self._data[k]

      def set_safety(self, model) -> None:
        self.seen["pandaStates"] = True
        self._data["pandaStates"] = [log.PandaState.new_message(safetyModel=model)]

    fake_card = Car.__new__(Car)
    fake_card.initialized_prev = True
    fake_card.topology_probe = probe
    fake_card._topology_relay_settle_frames = 0
    fake_card.sm = _FakeSM()

    # Pre-relay frame where 0x122 is still bridged onto Bus 0 (would contaminate T2 -> T1)
    pre_relay_frame = [(0, [(0x0FD, b"\x00" * 8, 0), (0x120, b"\x00" * 8, 0), (0x122, b"\x00" * 8, 0)])]
    t2_clean_frame = [(0, [
      (0x0FD, b"\x00" * 8, 0),
      (0x120, b"\x00" * 8, 0),
      (0x126, b"\x00" * 8, 2),
      (0x122, b"\x00" * 8, 2),
      (0x30F, b"\x00" * 8, 0),
    ])]

    # 1. Before pandaStates is seen -> ignored
    fake_card._maybe_feed_topology_probe(pre_relay_frame)
    self.assertEqual(probe.frames, 0)

    # 2. While safetyModel is elm327 / noOutput / silent / allOutput -> ignored
    SM = car.CarParams.SafetyModel
    for pre_model in (SM.elm327, SM.noOutput, SM.silent, SM.allOutput):
      fake_card.sm.set_safety(pre_model)
      fake_card._maybe_feed_topology_probe(pre_relay_frame)
      self.assertEqual(probe.frames, 0, f"Probe fed during pre-relay safetyModel={pre_model}")

    # 3. Switch to volkswagen: first TOPOLOGY_PROBE_SETTLE_FRAMES frames discarded (even with stale Bus 0 0x122)
    fake_card.sm.set_safety(SM.volkswagen)
    for _ in range(TOPOLOGY_PROBE_SETTLE_FRAMES):
      fake_card._maybe_feed_topology_probe(pre_relay_frame)
    self.assertEqual(probe.frames, 0)

    # 4. Next 5 clean post-relay T2 frames classify cleanly as T2 (Tier 1)
    for _ in range(5):
      fake_card._maybe_feed_topology_probe(t2_clean_frame)
    self.assertTrue(probe.done)
    assert probe.result is not None
    self.assertEqual(probe.result["topology_id"], "T2")
    self.assertEqual(probe.result["longitudinal_tier"], 1)

  def test_fix6_proactive_and_tbt_nan_negative_dt_overflow_and_param_parsing(self) -> None:
    # ProactiveLongitudinalController: NaN / negative dt and invalid preview_profile
    p_ctrl = ProactiveLongitudinalController(dt=0.05, params=self.params)
    p_ctrl.update(25.0, 1.0, adjacent_targets=[{"d_rel": 25.0, "y_rel": 2.4, "v_rel": -2.0, "v_y_rel": -0.6}])
    self.assertAlmostEqual(p_ctrl.cut_in_hold_timer, 1.0, places=3)

    res_nan_dt = p_ctrl.update(25.0, 1.0, adjacent_targets=[], dt=float("nan"))
    self.assertTrue(math.isfinite(p_ctrl.cut_in_hold_timer))
    self.assertLessEqual(res_nan_dt.a_max_clamp, 0.0)

    timer_before_neg = p_ctrl.cut_in_hold_timer
    p_ctrl.update(25.0, 1.0, adjacent_targets=[], dt=-10.0)
    self.assertAlmostEqual(p_ctrl.cut_in_hold_timer, timer_before_neg, places=6)

    res_bad_prof = p_ctrl.update(16.67, 0.3, stop_distance_m=105.0, preview_profile="invalid")  # type: ignore[arg-type]
    self.assertTrue(res_bad_prof.early_stop_active)

    # Overflow protection on huge finite speeds (1e200)
    res_big = compute_proactive_accel(
      v_ego=1e200,
      a_desired=0.5,
      adjacent_targets=[{"d_rel": 20.0, "y_rel": 2.0, "v_rel": -1e200, "v_y_rel": -1.0}],
      stop_distance_m=50.0,
    )
    self.assertTrue(math.isfinite(res_big.a_target))
    self.assertLessEqual(res_big.a_target, 0.0)

    # TurnByTurnController: NaN / negative dt never poisons _travelled; 1e200 never raises OverflowError
    tbt = TurnByTurnController(dt=0.05, params=self.params)
    maneuver = {"maneuver_type": "exit_right", "distance_m": 80.0, "target_speed_mps": 13.9, "road_name": "國道"}
    r1 = tbt.update(25.0, maneuver=maneuver, enabled=True, dt=float("nan"))
    self.assertEqual(r1.desire, "laneChangeRight")
    self.assertTrue(math.isfinite(tbt._travelled))
    r2 = tbt.update(25.0, maneuver=maneuver, enabled=True, dt=-5.0)
    self.assertEqual(r2.desire, "laneChangeRight")
    self.assertTrue(math.isfinite(tbt._travelled))

    nav_big = compute_nav_plan({"maneuver_type": "exit_right", "distance_m": 100.0, "target_speed_mps": 1e200}, 1e200)
    self.assertTrue(math.isfinite(nav_big.v_target_nav))
    self.assertTrue(math.isfinite(nav_big.a_target_nav))

    # String "0" from non-C++ params wrapper disables TurnByTurnController
    class _StrParams:
      def get(self, key: str, return_default: bool = False):
        if key == "TurnByTurnEnabled":
          return "0"
        return json.dumps(maneuver)

    tbt_str = TurnByTurnController(dt=0.05, params=_StrParams())
    r_disabled = tbt_str.update(25.0)
    self.assertEqual(r_disabled.desire, "none")
    self.assertEqual(r_disabled.a_target_nav, 0.0)

  def test_fix7_tier3_set_speed_floor_and_params_thread_bypass(self) -> None:
    CP = _make_audi_q3_cp(op_long=False)  # Tier 3 (pcmCruise=True)
    ctrl = Controls.__new__(Controls)
    ctrl.CP = CP
    ctrl.v_tsc_enabled = True
    ctrl.v_target_curve = 4.0  # 14.4 km/h (< 30 km/h GRA floor)
    ctrl.curvature = 0.0
    ctrl.desired_curvature = 0.0
    ctrl.calibrated_pose = None
    ctrl.steer_limited_by_safety = False
    ctrl.LoC = LongControl(CP)

    sent: dict[str, object] = {}

    class _FakePM:
      def send(self, service: str, msg) -> None:
        sent[service] = msg

    class _FakeSM:
      def __init__(self, v_cruise_cluster_kph: float) -> None:
        cs = car.CarState(vEgo=5.0, vCruiseCluster=v_cruise_cluster_kph, canValid=True)
        self._d = {
          "carState": cs,
          "longitudinalPlan": log.LongitudinalPlan.new_message(),
          "selfdriveState": log.SelfdriveState.new_message(),
          "driverAssistance": log.DriverAssistance.new_message(),
          "driverMonitoringState": log.DriverMonitoringState.new_message(),
          "carOutput": car.CarOutput.new_message(),
        }
        self.valid = {"driverAssistance": False}
        self.logMonoTime = {"longitudinalPlan": 0, "modelV2": 0}

      def __getitem__(self, k: str):
        return self._d[k]

    ctrl.pm = _FakePM()
    lac_log = log.ControlsState.LateralTorqueState.new_message()

    # Case 1: vCruiseCluster = 20 km/h (< 30 km/h) -> hudControl.setSpeed MUST NOT exceed 20 km/h
    ctrl.sm = _FakeSM(20.0)
    ctrl.publish(car.CarControl.new_message(), lac_log)
    cc_low = sent["carControl"].carControl
    self.assertAlmostEqual(cc_low.hudControl.setSpeed, 20.0 * CV.KPH_TO_MS, places=4)

    # Case 2: vCruiseCluster = 80 km/h -> slows down to 30 km/h GRA floor
    ctrl.sm = _FakeSM(80.0)
    ctrl.publish(car.CarControl.new_message(), lac_log)
    cc_high = sent["carControl"].carControl
    self.assertAlmostEqual(cc_high.hudControl.setSpeed, TIER3_GRA_MIN_SPEED_MS, places=4)

    # Params refresh efficiency: _refresh_params reads immediately when called directly
    ctrl.params = self.params
    self.params.put_bool("VisionTurnSpeedControl", False, block=True)
    self.params.put("AudiQ3CurveProfile", 2, block=True)
    ctrl._refresh_params()
    self.assertFalse(ctrl.v_tsc_enabled)
    self.assertEqual(ctrl.curve_profile, 2)
    self.params.put_bool("VisionTurnSpeedControl", True, block=True)
    self.params.put("AudiQ3CurveProfile", 0, block=True)
    ctrl._refresh_params()
    self.assertTrue(ctrl.v_tsc_enabled)
    self.assertEqual(ctrl.curve_profile, 0)

  # ---- M6 Phase 2 Tier-5 Hardening Regression Tests (B1 & B3) ----
  def test_b1_alka_brake_aborts_nudgeless_and_nav_lane_change(self) -> None:
    # 1. Brake during preLaneChange under ALKA (lateral_active=True) blocks transition to laneChangeStarting
    dh_pre = DesireHelper(params=self.params)
    cs_blink = car.CarState(vEgo=20.0, leftBlinker=True, leftBlindspot=False, steeringPressed=False, brakePressed=False)
    for _ in range(10):  # 0.5s < 0.8s nudgeless confirmation -> in preLaneChange
      dh_pre.update(cs_blink, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh_pre.lane_change_state, log.LaneChangeState.preLaneChange)
    self.assertEqual(dh_pre.desire, log.Desire.none)

    cs_brake_blink = car.CarState(vEgo=20.0, leftBlinker=True, leftBlindspot=False, steeringPressed=False, brakePressed=True)
    for _ in range(10):
      dh_pre.update(cs_brake_blink, lateral_active=True, lane_change_prob=0.5)
      self.assertEqual(dh_pre.lane_change_state, log.LaneChangeState.off)
      self.assertEqual(dh_pre.lane_change_direction, log.LaneChangeDirection.none)
      self.assertEqual(dh_pre.lane_change_timer, 0.0)
      self.assertEqual(dh_pre.desire, log.Desire.none)

    # 2. Brake during active nudgeless laneChangeStarting under ALKA immediately aborts
    dh_nud = DesireHelper(params=self.params)
    for _ in range(20):  # 1.0s >= 0.8s confirmation -> laneChangeStarting
      dh_nud.update(cs_blink, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh_nud.lane_change_state, log.LaneChangeState.laneChangeStarting)
    self.assertEqual(dh_nud.desire, log.Desire.laneChangeLeft)

    dh_nud.update(cs_brake_blink, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh_nud.lane_change_state, log.LaneChangeState.off)
    self.assertEqual(dh_nud.lane_change_direction, log.LaneChangeDirection.none)
    self.assertEqual(dh_nud.lane_change_timer, 0.0)
    self.assertEqual(dh_nud.desire, log.Desire.none)
    assert dh_nud.last_overtake_plan is not None
    self.assertEqual(dh_nud.last_overtake_plan.state, "idle")

    # Releasing brake while blinker stays continuously held does NOT spuriously re-start lane change
    dh_nud.update(cs_blink, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh_nud.lane_change_state, log.LaneChangeState.off)
    self.assertEqual(dh_nud.desire, log.Desire.none)

    # Toggling blinker off then on with brakePressed=False restores normal nudgeless lane change
    cs_off = car.CarState(vEgo=20.0, leftBlinker=False, brakePressed=False)
    dh_nud.update(cs_off, lateral_active=True, lane_change_prob=0.0)
    for _ in range(16):
      dh_nud.update(cs_blink, lateral_active=True, lane_change_prob=0.5)
    self.assertEqual(dh_nud.lane_change_state, log.LaneChangeState.laneChangeStarting)
    self.assertEqual(dh_nud.desire, log.Desire.laneChangeLeft)

    # 3. Brake suppresses Turn-by-Turn nav lane-change & turn desires under ALKA
    dh_nav = DesireHelper(params=self.params)
    exit_maneuver = {"maneuver_type": "exit_right", "distance_m": 60.0, "target_speed_mps": 13.9, "road_name": "國道一號"}
    cs_nav_brake = car.CarState(vEgo=25.0, brakePressed=True, rightBlindspot=False)
    dh_nav.update(cs_nav_brake, lateral_active=True, lane_change_prob=0.0, nav_maneuver=exit_maneuver)
    self.assertEqual(dh_nav.desire, log.Desire.none)

    # Normal Turn-by-Turn nav desire still works when brakePressed=False
    cs_nav_ok = car.CarState(vEgo=25.0, brakePressed=False, rightBlindspot=False)
    dh_nav.update(cs_nav_ok, lateral_active=True, lane_change_prob=0.0, nav_maneuver=exit_maneuver)
    self.assertEqual(dh_nav.desire, log.Desire.laneChangeRight)

  def test_q3_maneuver_is_withheld_when_blindspot_data_or_vehicle_inputs_are_unavailable(self):
    from openpilot.selfdrive.controls.lib.auto_overtake import maneuver_inputs_ready

    cp = _make_audi_q3_cp()
    nav = {"maneuver_type": "exit_right", "distance_m": 70.0}
    for reason in ("no_blindspot", "invalid_can", "factory_braking"):
      with self.subTest(reason=reason):
        dh = DesireHelper(params=self.params)
        cs = car.CarState(vEgo=27.0, canValid=True, blindspotDataFresh=True)
        ready = maneuver_inputs_ready(cp, cs)
        self.assertTrue(ready)
        dh.update(cs, True, 0.5, nav_maneuver=nav, maneuver_ready=ready)
        self.assertEqual(dh.desire, log.Desire.laneChangeRight)
        if reason == "no_blindspot":
          cs.blindspotDataFresh = False
        elif reason == "invalid_can":
          cs.canValid = False
        else:
          cs.stockAeb = True
        ready = maneuver_inputs_ready(cp, cs)
        self.assertFalse(ready)
        for _ in range(100):
          dh.update(cs, True, 0.5, v_cruise=32.0, has_lead=True, v_lead=18.0, d_lead=35.0,
                    nav_maneuver=nav, maneuver_ready=ready)
          self.assertEqual(dh.desire, log.Desire.none)
          self.assertEqual(dh.last_nav_plan.desire, "none")
          self.assertEqual(dh.last_overtake_plan.desire, "none")
          self.assertEqual(dh.last_overtake_plan.overtake_accel_boost, 0.0)

  def test_b3_modeld_desire_helper_wiring(self) -> None:
    # 1. Verify modeld.py AST subscribes to radarState and passes full kwargs to DH.update()
    modeld_path = Path(__file__).resolve().parents[2] / "modeld" / "modeld.py"
    tree = ast.parse(modeld_path.read_text(encoding="utf-8"))

    submaster_has_radar = False
    dh_update_kwargs: set[str] = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "SubMaster" and node.args:
          if isinstance(node.args[0], ast.List):
            services = [elt.value for elt in node.args[0].elts if isinstance(elt, ast.Constant)]
            if "radarState" in services:
              submaster_has_radar = True
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "update":
          if isinstance(node.func.value, ast.Name) and node.func.value.id == "DH":
            dh_update_kwargs.update(kw.arg for kw in node.keywords if kw.arg is not None)

    self.assertTrue(submaster_has_radar, "modeld.py SubMaster must subscribe to radarState")
    for expected_kw in ("v_cruise", "has_lead", "v_lead", "d_lead", "left_lane_safe", "right_lane_safe", "rhd"):
      self.assertIn(expected_kw, dh_update_kwargs, f"modeld.py DH.update missing keyword arg {expected_kw}")

    # 2. Verify extract_desire_inputs() before radarState is seen and with unset vCruise (255)
    sm = messaging.SubMaster(["carState", "radarState"], ignore_alive=["radarState"], ignore_avg_freq=["radarState"])
    cs_unset = messaging.new_message("carState")
    cs_unset.carState.vEgo = 26.0
    cs_unset.carState.vCruise = 255.0
    sm.update_msgs(1.0, [cs_unset.as_reader()])

    pre_inputs = extract_desire_inputs(sm, None, False)
    self.assertFalse(pre_inputs["has_lead"])
    self.assertEqual(pre_inputs["v_cruise"], 0.0)
    self.assertFalse(pre_inputs["left_lane_safe"])
    self.assertFalse(pre_inputs["right_lane_safe"])
    self.assertFalse(pre_inputs["rhd"])

    # 3. Build real capnp modelV2 helper (clear vs barrier-blocked adjacent lane)
    def _build_model_v2(left_edge_y: float, right_edge_y: float):
      msg = messaging.new_message("modelV2")
      m = msg.modelV2
      m.init("roadEdges", 2)
      m.roadEdges[0].y = [left_edge_y, left_edge_y]
      m.roadEdges[1].y = [right_edge_y, right_edge_y]
      m.init("laneLines", 4)
      m.laneLines[0].y = [-5.4, -5.4]
      m.laneLines[1].y = [-1.8, -1.8]
      m.laneLines[2].y = [1.8, 1.8]
      m.laneLines[3].y = [5.4, 5.4]
      m.laneLineProbs = [0.9, 0.9, 0.9, 0.9]
      return m

    cs_msg = messaging.new_message("carState")
    cs_msg.carState.vEgo = 26.0
    cs_msg.carState.vCruise = 110.0
    radar_msg = messaging.new_message("radarState")
    radar_msg.radarState.leadOne.present = True
    radar_msg.radarState.leadOne.vLead = 20.0
    radar_msg.radarState.leadOne.dRel = 35.0
    sm.update_msgs(2.0, [cs_msg.as_reader(), radar_msg.as_reader()])

    clear_model = _build_model_v2(left_edge_y=-5.8, right_edge_y=5.8)
    inputs_lhd = extract_desire_inputs(sm, clear_model, False)
    self.assertTrue(inputs_lhd["has_lead"])
    self.assertAlmostEqual(inputs_lhd["v_lead"], 20.0, places=4)
    self.assertAlmostEqual(inputs_lhd["d_lead"], 35.0, places=4)
    self.assertAlmostEqual(inputs_lhd["v_cruise"], 110.0 * CV.KPH_TO_MS, places=4)
    self.assertTrue(inputs_lhd["left_lane_safe"])
    self.assertTrue(inputs_lhd["right_lane_safe"])
    self.assertFalse(inputs_lhd["rhd"])

    # Live DesireHelper driven by modeld extract_desire_inputs triggers LHD overtake -> laneChangeLeft
    dh_lhd = DesireHelper(params=self.params)
    for _ in range(85):
      dh_lhd.update(sm["carState"], True, 0.5, **inputs_lhd)
    self.assertEqual(dh_lhd.desire, log.Desire.laneChangeLeft)

    # RHD mode triggers overtake -> laneChangeRight
    inputs_rhd = extract_desire_inputs(sm, clear_model, True)
    self.assertTrue(inputs_rhd["rhd"])
    dh_rhd = DesireHelper(params=self.params)
    for _ in range(85):
      dh_rhd.update(sm["carState"], True, 0.5, **inputs_rhd)
    self.assertEqual(dh_rhd.desire, log.Desire.laneChangeRight)

    # Left barrier (0.2 m clearance) -> left_lane_safe=False blocks BOTH overtake & nudgeless left lane change
    blocked_model = _build_model_v2(left_edge_y=-2.0, right_edge_y=5.8)
    inputs_blocked = extract_desire_inputs(sm, blocked_model, False)
    self.assertFalse(inputs_blocked["left_lane_safe"])
    self.assertTrue(inputs_blocked["right_lane_safe"])

    dh_blocked = DesireHelper(params=self.params)
    for _ in range(85):
      dh_blocked.update(sm["carState"], True, 0.5, **inputs_blocked)
    self.assertEqual(dh_blocked.desire, log.Desire.none)
    assert dh_blocked.last_overtake_plan is not None
    self.assertTrue(dh_blocked.last_overtake_plan.blocked_by_vision)

    cs_left_blink = messaging.new_message("carState")
    cs_left_blink.carState.vEgo = 20.0
    cs_left_blink.carState.leftBlinker = True
    sm.update_msgs(3.0, [cs_left_blink.as_reader(), radar_msg.as_reader()])
    inputs_blink_blocked = extract_desire_inputs(sm, blocked_model, False)
    dh_nud_blocked = DesireHelper(params=self.params)
    for _ in range(25):
      dh_nud_blocked.update(sm["carState"], True, 0.5, **inputs_blink_blocked)
    self.assertEqual(dh_nud_blocked.desire, log.Desire.none)

  def test_cross_verify_navd_bridge_fail_closed_and_radar_vlat_estimator(self) -> None:
    from types import SimpleNamespace
    from openpilot.selfdrive.controls.lib.turn_by_turn import maneuver_from_nav_instruction
    from openpilot.selfdrive.controls.lib.longitudinal_planner import extract_adjacent_targets

    # 1. navd navInstruction -> TurnByTurn maneuver conversion
    nav_exit = SimpleNamespace(
      maneuverType="off ramp",
      maneuverModifier="slight right",
      maneuverDistance=180.0,
      maneuverPrimaryText="林口交流道",
    )
    m_exit = maneuver_from_nav_instruction(nav_exit)
    self.assertIsNotNone(m_exit)
    assert m_exit is not None
    self.assertEqual(m_exit["maneuver_type"], "exit_right")
    self.assertAlmostEqual(m_exit["distance_m"], 180.0)
    self.assertEqual(m_exit["road_name"], "林口交流道")

    nav_turn = SimpleNamespace(
      maneuverType="turn",
      maneuverModifier="left",
      maneuverDistance=45.0,
      maneuverPrimaryText="忠孝東路",
    )
    m_turn = maneuver_from_nav_instruction(nav_turn)
    assert m_turn is not None
    self.assertEqual(m_turn["maneuver_type"], "turn_left")

    # 2. Fail-closed when non-None modelV2 has empty roadEdges/laneLines
    empty_model = log.ModelDataV2()
    self.assertFalse(evaluate_vision_lane_clearance(empty_model, "left"))
    self.assertFalse(evaluate_vision_lane_clearance(empty_model, "right"))

    # 3. Stateful radarState yRel differentiation detects closing cut-in even with deprecated.vLat == 0.0
    hist: dict[str, tuple[float, float]] = {}
    r1 = log.RadarState(leadTwo=log.RadarState.LeadData(present=True, dRel=24.0, yRel=2.6, vRel=-2.0))
    r2 = log.RadarState(leadTwo=log.RadarState.LeadData(present=True, dRel=23.9, yRel=2.55, vRel=-2.0))
    extract_adjacent_targets(None, r1, 25.0, lead_y_hist=hist, dt=0.05)
    tgts = extract_adjacent_targets(None, r2, 25.0, lead_y_hist=hist, dt=0.05)
    self.assertEqual(len(tgts), 1)
    self.assertLess(tgts[0]["v_y_rel"], -0.5)  # -1.0 m/s inward closing toward ego lane


if __name__ == "__main__":
  unittest.main()
