import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from opendbc.can import CANPacker, CANParser
from opendbc.car import DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.car_helpers import fingerprint as run_fingerprint, get_car
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.disable_ecu import disable_ecu
from opendbc.car.volkswagen.carcontroller import (
  HCA_HYSTERESIS_REENTRY_ANGLE_DEG,
  HCA_MAX_ABS_ANGLE_FULL_DEG,
  HCA_MAX_ABS_ANGLE_STANDBY_DEG,
  HCA_MAX_ABS_RATE_FULL_DEG_S,
  HCA_MAX_ABS_RATE_STANDBY_DEG_S,
  compute_hca_envelope_scale,
)
from opendbc.car.volkswagen.fingerprints import FW_VERSIONS
from opendbc.car.volkswagen.harness import (
  AudiQ3HarnessMode,
  MQBHarnessTopology,
  classify_mqb_harness,
  deserialize_detected_topology,
  detected_topology_to_dict,
  parse_bus_addrs_json,
  serialize_detected_topology,
  to_detected_topology_json,
)
from opendbc.car.volkswagen.interface import CarInterface, apply_q3_j533_firmware_limits
from opendbc.car.volkswagen.values import (
  CAR,
  CanBus,
  VOLKSWAGEN_RX_OFFSET,
  VolkswagenFlags,
  VolkswagenSafetyFlags,
  WMI,
  match_fw_to_car_fuzzy,
)
from opendbc.safety.tests.libsafety import libsafety_py

LongCtrlState = structs.CarControl.Actuators.LongControlState


class MQBCanPlant:
  """Generates valid CRC/counter-authenticated vw_mqb CAN frames at 100Hz for closed-loop CFFI co-simulation."""

  def __init__(self, pt_bus: int = 0, cam_bus: int = 2, radar_bus: int | None = 2, bsm_bus: int | None = None):
    self.packer = CANPacker("vw_mqb")
    self.pt_bus = pt_bus
    self.cam_bus = cam_bus
    self.radar_bus = radar_bus
    self.bsm_bus = bsm_bus
    self.step_idx = 0

  def step_frames(
    self,
    *,
    v_kph: float = 50.0,
    tsk_status: int = 3,
    gas_raw: float = 0.0,
    brake_pressed: bool = False,
    esp_hold: bool = False,
    steer_angle_deg: float = 0.0,
    steer_rate_deg: float = 0.0,
    driver_torque: float = 0.0,
    hca_status: int = 5,
    gear_shifter_val: int = 8,  # 'D' in Gateway_73.GE_Fahrstufe
    stock_cruise_kph: float = 80.0,
    acc_type: int = 2,
    kbi_variante: int | None = None,
    left_bsm: bool = False,
    right_bsm: bool = False,
    stock_hca_cam: bool = True,
    factory_aeb: bool = False,
    gra_cancel: bool = False,
    gra_set: bool = False,
    gra_resume: bool = False,
  ) -> list[CanData]:
    i = self.step_idx
    msgs: list[CanData] = []

    # 100Hz PT messages: ESP_19, LWI_01, LH_EPS_03
    msgs.append(self.packer.make_can_msg("ESP_19", self.pt_bus, {
      "ESP_VL_Radgeschw_02": v_kph,
      "ESP_VR_Radgeschw_02": v_kph,
      "ESP_HL_Radgeschw_02": v_kph,
      "ESP_HR_Radgeschw_02": v_kph,
    }))
    msgs.append(self.packer.make_can_msg("LWI_01", self.pt_bus, {
      "LWI_Lenkradwinkel": abs(steer_angle_deg),
      "LWI_VZ_Lenkradwinkel": 1 if steer_angle_deg < 0 else 0,
      "LWI_Lenkradw_Geschw": abs(steer_rate_deg),
      "LWI_VZ_Lenkradw_Geschw": 1 if steer_rate_deg < 0 else 0,
    }))
    msgs.append(self.packer.make_can_msg("LH_EPS_03", self.pt_bus, {
      "EPS_Berechneter_LW": abs(steer_angle_deg),
      "EPS_VZ_BLW": 1 if steer_angle_deg < 0 else 0,
      "EPS_Lenkmoment": abs(driver_torque),
      "EPS_VZ_Lenkmoment": 1 if driver_torque < 0 else 0,
      "EPS_HCA_Status": hca_status,
    }))

    # 50Hz PT messages: ESP_05, ESP_21, TSK_06, Motor_20
    if i % 2 == 0:
      msgs.append(self.packer.make_can_msg("ESP_05", self.pt_bus, {
        "ESP_Fahrer_bremst": 1 if brake_pressed else 0,
      }))
      msgs.append(self.packer.make_can_msg("ESP_21", self.pt_bus, {
        "ESP_v_Signal": v_kph,
        "ESP_Haltebestaetigung": 1 if esp_hold else 0,
      }))
      msgs.append(self.packer.make_can_msg("TSK_06", self.pt_bus, {
        "TSK_Status": tsk_status,
      }))
      msgs.append(self.packer.make_can_msg("Motor_20", self.pt_bus, {
        "MO_Fahrpedalrohwert_01": gas_raw,
      }))
      msgs.append(self.packer.make_can_msg("Kombi_01", self.pt_bus, {
        "KBI_angez_Geschw": v_kph,
      }))

    # 33Hz GRA_ACC_01
    if i % 3 == 0:
      msgs.append(self.packer.make_can_msg("GRA_ACC_01", self.pt_bus, {
        "GRA_Hauptschalter": 1 if tsk_status in (2, 3, 4, 5) else 0,
        "GRA_Abbrechen": 1 if gra_cancel else 0,
        "GRA_Tip_Setzen": 1 if gra_set else 0,
        "GRA_Tip_Wiederaufnahme": 1 if gra_resume else 0,
      }))

    # 10Hz PT messages: Motor_14, Gateway_72, Gateway_73, Airbag_02, Blinkmodi_02
    if i % 10 == 0:
      msgs.append(self.packer.make_can_msg("Motor_14", self.pt_bus, {
        "MO_Fahrer_bremst": 1 if brake_pressed else 0,
      }))
      msgs.append(self.packer.make_can_msg("Gateway_72", self.pt_bus, {}))
      msgs.append(self.packer.make_can_msg("Gateway_73", self.pt_bus, {
        "GE_Fahrstufe": gear_shifter_val,
      }))
      msgs.append(self.packer.make_can_msg("Airbag_02", self.pt_bus, {
        "AB_Gurtschloss_FA": 3,
      }))
      msgs.append(self.packer.make_can_msg("Blinkmodi_02", self.pt_bus, {}))
      if kbi_variante is not None:
        msgs.append(self.packer.make_can_msg("Kombi_03", self.pt_bus, {
          "KBI_Variante": kbi_variante,
        }))

    # Camera messages on cam_bus
    if stock_hca_cam and i % 2 == 0:
      msgs.append(self.packer.make_can_msg("HCA_01", self.cam_bus, {
        "HCA_01_Status_HCA": 3,
      }))
    if i % 10 == 0:
      msgs.append(self.packer.make_can_msg("LDW_02", self.cam_bus, {}))

    # Optional radar messages on radar_bus
    if self.radar_bus is not None:
      if i % 2 == 0:
        msgs.append(self.packer.make_can_msg("ACC_06", self.radar_bus, {
          "ACC_Typ": acc_type,
          "ACC_Status_ACC": 3 if tsk_status in (3, 4, 5) else 2,
          "ACC_Sollbeschleunigung_02": 3.01,
        }))
        msgs.append(self.packer.make_can_msg("ACC_10", self.radar_bus, {
          "PCF_Time_to_collision": 2.55,
          "ANB_Teilbremsung_Freigabe": factory_aeb,
        }))
      if i % 6 == 0:
        msgs.append(self.packer.make_can_msg("ACC_02", self.radar_bus, {
          "ACC_Wunschgeschw_02": stock_cruise_kph,
          "ACC_Gesetzte_Zeitluecke": 3,
          "ACC_Abstandsindex": 8,
        }))

    # Optional BSM messages on bsm_bus
    if self.bsm_bus is not None and i % 5 == 0:
      msgs.append(self.packer.make_can_msg("SWA_01", self.bsm_bus, {
        "SWA_Infostufe_SWA_li": 1 if left_bsm else 0,
        "SWA_Warnung_SWA_li": 1 if left_bsm else 0,
        "SWA_Infostufe_SWA_re": 1 if right_bsm else 0,
        "SWA_Warnung_SWA_re": 1 if right_bsm else 0,
      }))

    self.step_idx += 1
    return [CanData(*m) for m in msgs]


def _init_libsafety(CP: structs.CarParams):
  safety = libsafety_py.libsafety
  cfg = CP.safetyConfigs[-1]
  res = safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam)
  assert res == 0, f"set_safety_hooks failed: {cfg}"
  safety.init_tests()
  return safety


class TestAudiQ3HarnessTopologyEngine(unittest.TestCase):
  """F4: Custom Harness Topology Engine (T1-T5, T_RADARLESS, modes 0..5, validation, JSON, CanBus)."""

  PT_BASE = [0x040, 0x086, 0x09F, 0x0AD, 0x0B2, 0x0FD, 0x106, 0x120, 0x121, 0x12B, 0x3BE]
  CAM_BASE = [0x126, 0x397]
  RADAR_BASE = [0x117, 0x122, 0x12E, 0x2A9, 0x30C]

  def test_release_preserves_radar_in_legacy_configurations(self):
    for mode in AudiQ3HarnessMode:
      settings = {"AUDI_Q3_HARNESS_MODE": str(int(mode)), "AUDI_Q3_UDS_OPT_IN": "1", "AUDI_Q3_UDS_SILENCED": "1"}
      with patch.dict(os.environ, settings):
        for radar_bus in (None, 0, 1, 2):
          for alpha_long in (False, True):
            with self.subTest(mode=mode, radar_bus=radar_bus, alpha_long=alpha_long):
              fp = gen_empty_fingerprint()
              fp[0].update(dict.fromkeys(self.PT_BASE, 8))
              fp[2].update(dict.fromkeys(self.CAM_BASE, 8))
              if radar_bus is not None:
                fp[radar_bus].update(dict.fromkeys(self.RADAR_BASE, 8))
              cp = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long, True, False)
              self.assertFalse(cp.openpilotLongitudinalControl)
              self.assertFalse(cp.flags & VolkswagenFlags.UDS_RADAR_DISABLE)
              forbidden = VolkswagenSafetyFlags.LONG_CONTROL | VolkswagenSafetyFlags.AEB_SPOOF | VolkswagenSafetyFlags.ALWAYS_ON_LATERAL
              self.assertFalse(cp.safetyConfigs[-1].safetyParam & forbidden)
              if radar_bus is None:
                self.assertTrue(cp.dashcamOnly)

              # Even a cached CP containing the retired flags cannot silence the radar.
              cp.flags |= int(VolkswagenFlags.UDS_RADAR_DISABLE)
              cp.safetyConfigs[-1].safetyParam |= int(forbidden)
              def no_bus_io(*args, **kwargs):
                self.fail("Unexpected bus I/O during Q3 startup or shutdown")
              CarInterface.init(cp, no_bus_io, no_bus_io)
              CarInterface.deinit(cp, no_bus_io, no_bus_io)

  def test_cached_q3_configuration_with_retired_flags_cannot_transmit(self):
    fp = gen_empty_fingerprint()
    fp[0] = dict.fromkeys(self.PT_BASE, 8)
    fp[2] = dict.fromkeys(self.CAM_BASE + self.RADAR_BASE, 8)
    for vehicle_flag, safety_flag in (
      (VolkswagenFlags.RADARLESS, 0),
      (VolkswagenFlags.UDS_RADAR_DISABLE, 0),
      (0, VolkswagenSafetyFlags.AEB_SPOOF),
      (0, VolkswagenSafetyFlags.ALWAYS_ON_LATERAL),
    ):
      with self.subTest(vehicle_flag=vehicle_flag, safety_flag=safety_flag):
        cp = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], False, True, False)
        cp.flags |= int(vehicle_flag)
        cp.safetyConfigs[-1].safetyParam |= int(safety_flag)
        ci = CarInterface(cp)
        plant = MQBCanPlant()
        cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
        cc.actuators.accel = 1.0
        cc.actuators.torque = 0.5
        for frame in range(30):
          ts = (frame + 1) * 10_000_000
          ci.update([(ts, plant.step_frames(tsk_status=2 if frame < 12 else 3))])
          output, sends = ci.apply(cc.as_reader(), ts)
          self.assertEqual(sends, [])
          self.assertEqual(output.torque, 0.0)
          self.assertEqual(output.accel, 0.0)

  def test_auto_classify_all_six_topologies(self):
    # T1: Camera-only harness (0x122 on Bus 0) -> safe Tier 3 fallback by default
    t1 = classify_mqb_harness({0: self.PT_BASE + self.RADAR_BASE + [0x30F], 1: [], 2: self.CAM_BASE})
    self.assertEqual(t1.topology_id, "T1")
    self.assertEqual((t1.pt_bus, t1.cam_bus, t1.radar_bus, t1.bsm_bus), (0, 2, 0, 0))
    self.assertEqual(t1.longitudinal_tier, 3)
    self.assertFalse(t1.uds_radar_silenced)
    self.assertFalse(t1.openpilot_longitudinal_enabled)

    # T1 with uds_opt_in=True and uds_radar_silenced=True -> Tier 2
    t1_t2 = classify_mqb_harness(
      {0: self.PT_BASE + [0x30F], 1: [], 2: self.CAM_BASE},
      harness_mode=0,
      uds_opt_in=True,
      uds_radar_silenced=True,
    )
    self.assertEqual(t1_t2.topology_id, "T1")
    self.assertEqual(t1_t2.longitudinal_tier, 2)
    self.assertTrue(t1_t2.uds_radar_silenced)
    self.assertTrue(t1_t2.openpilot_longitudinal_enabled)

    # T2: 4-wire Extended-CAN relay (0x122 on Bus 2, Bus 1 empty) -> Tier 1
    t2 = classify_mqb_harness({0: self.PT_BASE, 1: [], 2: self.CAM_BASE + self.RADAR_BASE + [0x30F]})
    self.assertEqual(t2.topology_id, "T2")
    self.assertEqual((t2.pt_bus, t2.cam_bus, t2.radar_bus, t2.bsm_bus), (0, 2, 2, 2))
    self.assertEqual(t2.longitudinal_tier, 1)
    self.assertTrue(t2.openpilot_longitudinal_enabled)

    # T2 with only 0x30F BSM on Bus 1 stays T2 (not T4!)
    t2_bsm1 = classify_mqb_harness({0: self.PT_BASE, 1: [0x30F], 2: self.CAM_BASE + self.RADAR_BASE})
    self.assertEqual(t2_bsm1.topology_id, "T2")
    self.assertEqual(t2_bsm1.bsm_bus, 1)

    # T3: Dual-tap camera + Bus 1 isolated radar -> Tier 1
    t3 = classify_mqb_harness({0: self.PT_BASE, 1: self.RADAR_BASE + [0x30F], 2: self.CAM_BASE})
    self.assertEqual(t3.topology_id, "T3")
    self.assertEqual((t3.pt_bus, t3.cam_bus, t3.radar_bus, t3.bsm_bus), (0, 2, 1, 1))
    self.assertEqual(t3.longitudinal_tier, 1)

    # T4: 6-wire J533 gateway harness (Bus 1 has Powertrain CAN, Bus 2 has isolated radar) -> Tier 1
    t4 = classify_mqb_harness({0: self.PT_BASE, 1: [0x040, 0x086, 0x0B2, 0x0FD], 2: self.CAM_BASE + self.RADAR_BASE})
    self.assertEqual(t4.topology_id, "T4")
    self.assertEqual((t4.pt_bus, t4.cam_bus, t4.radar_bus), (0, 2, 2))
    self.assertEqual(t4.longitudinal_tier, 1)

    # Pre-relay T4 (during SAFETY_ELM327 when relay bridges Bus 0 <-> Bus 2 and Bus 1 has PT) -> T4
    t4_prerelay = classify_mqb_harness({
      0: self.PT_BASE + self.CAM_BASE + self.RADAR_BASE,
      1: [0x040, 0x086, 0x0B2, 0x0FD],
      2: self.PT_BASE + self.CAM_BASE + self.RADAR_BASE,
    })
    self.assertEqual(t4_prerelay.topology_id, "T4")
    self.assertEqual(t4_prerelay.longitudinal_tier, 1)

    # T5: Reversed Bus 0 / Bus 2 orientation (PT on Bus 2, camera + radar on Bus 0) -> Tier 1
    t5 = classify_mqb_harness({0: self.CAM_BASE + self.RADAR_BASE, 1: [], 2: self.PT_BASE + [0x30F]})
    self.assertEqual(t5.topology_id, "T5")
    self.assertEqual((t5.pt_bus, t5.cam_bus, t5.radar_bus, t5.bsm_bus), (2, 0, 0, 2))
    self.assertEqual(t5.longitudinal_tier, 1)

    # T_RADARLESS: PT on Bus 0, Camera on Bus 2, zero radar frames -> Tier 1
    tr = classify_mqb_harness({0: self.PT_BASE, 1: [], 2: self.CAM_BASE})
    self.assertEqual(tr.topology_id, "T_RADARLESS")
    self.assertIsNone(tr.radar_bus)
    self.assertEqual(tr.longitudinal_tier, 1)

    # Completely empty buses -> conservative T1 Tier 3
    empty = classify_mqb_harness({0: [], 1: [], 2: []})
    self.assertEqual(empty.topology_id, "T1")
    self.assertEqual(empty.longitudinal_tier, 3)

  def test_manual_override_modes_1_to_5(self):
    t1_buses = {0: self.PT_BASE + self.RADAR_BASE, 1: [], 2: self.CAM_BASE}

    m1 = classify_mqb_harness(t1_buses, harness_mode=AudiQ3HarnessMode.J533_RADAR_BUS2)
    self.assertEqual((m1.topology_id, m1.pt_bus, m1.cam_bus, m1.radar_bus, m1.longitudinal_tier), ("T2", 0, 2, 2, 1))

    m2 = classify_mqb_harness(t1_buses, harness_mode=AudiQ3HarnessMode.DUALTAP_RADAR_BUS1)
    self.assertEqual((m2.topology_id, m2.pt_bus, m2.cam_bus, m2.radar_bus, m2.longitudinal_tier), ("T3", 0, 2, 1, 1))

    m3_unsilenced = classify_mqb_harness(t1_buses, harness_mode=AudiQ3HarnessMode.CAMERA_UDS_DISABLE, uds_radar_silenced=False)
    self.assertEqual((m3_unsilenced.topology_id, m3_unsilenced.longitudinal_tier, m3_unsilenced.uds_radar_silenced), ("T1", 3, False))

    m3_silenced = classify_mqb_harness(t1_buses, harness_mode=AudiQ3HarnessMode.CAMERA_UDS_DISABLE, uds_radar_silenced=True)
    self.assertEqual((m3_silenced.topology_id, m3_silenced.longitudinal_tier, m3_silenced.uds_radar_silenced), ("T1", 2, True))

    m4 = classify_mqb_harness({0: self.PT_BASE, 1: [], 2: self.CAM_BASE + self.RADAR_BASE},
                              harness_mode=AudiQ3HarnessMode.CAMERA_STOCK_ACC_SMART_SPEED)
    self.assertEqual((m4.topology_id, m4.longitudinal_tier), ("T1", 3))

    m5 = classify_mqb_harness(t1_buses, harness_mode=AudiQ3HarnessMode.RADARLESS_FORCE_OP_LONG)
    self.assertEqual((m5.topology_id, m5.radar_bus, m5.longitudinal_tier), ("T_RADARLESS", None, 1))

  def test_strict_validation_errors(self):
    bad_modes: tuple[Any, ...] = (True, False, -1, 6, 99, "0", None, 1.5)
    for bad_mode in bad_modes:
      with self.assertRaises(ValueError):
        classify_mqb_harness({0: [], 1: [], 2: []}, harness_mode=bad_mode)

    bad_buses_list: tuple[Any, ...] = ([], "not_a_dict", {-1: []}, {3: []}, {4: []}, {"3": []}, {"bus0": []}, {True: []})
    for bad_buses in bad_buses_list:
      with self.assertRaises(ValueError):
        classify_mqb_harness(bad_buses)

    bad_addrs_list: tuple[Any, ...] = ({0: [-1]}, {0: [0x20000000]}, {0: [True]}, {0: ["not_hex"]}, {0: "123"})
    for bad_addrs in bad_addrs_list:
      with self.assertRaises(ValueError):
        classify_mqb_harness(bad_addrs)

    with self.assertRaises(ValueError):
      parse_bus_addrs_json("{malformed_json")

  def test_detected_topology_json_schema_and_roundtrip(self):
    raw_json = '{"0": ["0x86", 178, 288], "1": ["0x30f"], "2": ["0x122", "0x397"]}'
    parsed = parse_bus_addrs_json(raw_json)
    self.assertEqual(parsed, {0: [0x86, 0xB2, 0x120], 1: [0x30F], 2: [0x122, 0x397]})

    topo = classify_mqb_harness(parsed)
    self.assertIsInstance(topo, MQBHarnessTopology)
    as_json = to_detected_topology_json(topo)
    self.assertEqual(as_json, serialize_detected_topology(topo))
    self.assertEqual(as_json, topo.to_detected_topology_json())

    obj = json.loads(as_json)
    expected_keys = {
      "topology_id",
      "harness_mode",
      "pt_bus",
      "cam_bus",
      "radar_bus",
      "bsm_bus",
      "longitudinal_tier",
      "uds_radar_silenced",
      "bus_addrs",
      "openpilot_longitudinal_enabled",
      "summary_zh_tw",
    }
    self.assertEqual(set(obj.keys()), expected_keys)
    self.assertEqual(set(obj["bus_addrs"].keys()), {"0", "1", "2"})
    self.assertTrue(obj["openpilot_longitudinal_enabled"])
    self.assertIn("Tier 1", obj["summary_zh_tw"])
    self.assertEqual(obj, detected_topology_to_dict(topo))

    restored = deserialize_detected_topology(as_json)
    self.assertEqual(restored, topo)

    # Swapped T5 zero-radar classification under uds_radar_silenced=True vs False (Defect #2)
    t5_no_radar = {0: self.CAM_BASE, 1: [], 2: self.PT_BASE + [0x30F]}
    t5_silenced = classify_mqb_harness(t5_no_radar, harness_mode=0, uds_opt_in=True, uds_radar_silenced=True)
    self.assertEqual((t5_silenced.topology_id, t5_silenced.pt_bus, t5_silenced.cam_bus, t5_silenced.radar_bus), ("T5", 2, 0, None))
    self.assertEqual((t5_silenced.longitudinal_tier, t5_silenced.uds_radar_silenced), (2, True))

    t5_mode3 = classify_mqb_harness(t5_no_radar, harness_mode=AudiQ3HarnessMode.CAMERA_UDS_DISABLE, uds_radar_silenced=True)
    self.assertEqual((t5_mode3.topology_id, t5_mode3.pt_bus, t5_mode3.cam_bus, t5_mode3.longitudinal_tier), ("T5", 2, 0, 2))

    t5_radarless = classify_mqb_harness(t5_no_radar, harness_mode=0, uds_opt_in=False, uds_radar_silenced=False)
    self.assertEqual((t5_radarless.topology_id, t5_radarless.radar_bus, t5_radarless.longitudinal_tier), ("T5", None, 1))

    # Strict ValueError validation on malformed/missing/wrong-type/bool/out-of-range fields (Defect #6)
    base_valid = detected_topology_to_dict(topo)
    bad_topology_payloads: list[Any] = [
      "{}",
      "[]",
      "null",
      "{bad_json",
      123,
      {k: v for k, v in base_valid.items() if k != "topology_id"},
      {k: v for k, v in base_valid.items() if k != "longitudinal_tier"},
      {k: v for k, v in base_valid.items() if k != "pt_bus"},
      {k: v for k, v in base_valid.items() if k != "cam_bus"},
      {**base_valid, "topology_id": "T99"},
      {**base_valid, "topology_id": 1},
      {**base_valid, "longitudinal_tier": None},
      {**base_valid, "longitudinal_tier": True},
      {**base_valid, "longitudinal_tier": 0},
      {**base_valid, "longitudinal_tier": 99},
      {**base_valid, "pt_bus": True},
      {**base_valid, "pt_bus": 1},
      {**base_valid, "cam_bus": False},
      {**base_valid, "cam_bus": 1},
      {**base_valid, "pt_bus": 0, "cam_bus": 0},
      {**base_valid, "radar_bus": True},
      {**base_valid, "radar_bus": 3},
      {**base_valid, "bsm_bus": False},
      {**base_valid, "bsm_bus": -1},
      {**base_valid, "harness_mode": True},
      {**base_valid, "harness_mode": 6},
      {**base_valid, "uds_radar_silenced": 1},
      {**base_valid, "uds_radar_silenced": "true"},
      {**base_valid, "summary_zh_tw": 42},
      {**base_valid, "openpilot_longitudinal_enabled": "yes"},
      {**base_valid, "bus_addrs": None},
      {**base_valid, "bus_addrs": {"9": [0x120]}},
    ]
    for bad_payload in bad_topology_payloads:
      with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_payload!r}"):
        deserialize_detected_topology(bad_payload)

  def test_safety_flags_and_canbus_offsets_and_capnp_roundtrip(self):
    self.assertEqual(VolkswagenSafetyFlags.LONG_CONTROL.value, 1)
    self.assertEqual(VolkswagenSafetyFlags.ALWAYS_ON_LATERAL.value, 2)
    self.assertEqual(VolkswagenSafetyFlags.MEB_ALT_CRC.value, 2)
    self.assertEqual(VolkswagenSafetyFlags.RADAR_BUS1.value, 4)
    self.assertEqual(VolkswagenSafetyFlags.AEB_SPOOF.value, 8)
    self.assertEqual(VolkswagenSafetyFlags.BUS_SWAP.value, 16)

    for offset in (0, 4):
      fp_t3 = gen_empty_fingerprint()
      fp_t3[offset + 0] = {a: 8 for a in self.PT_BASE}
      fp_t3[offset + 1] = {a: 8 for a in self.RADAR_BASE + [0x30F]}
      fp_t3[offset + 2] = {a: 8 for a in self.CAM_BASE}

      cp_t3 = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_t3, [], alpha_long=False, is_release=True, docs=False)
      cp_roundtrip = cp_t3.as_reader()
      can_t3 = CanBus(cp_roundtrip)

      self.assertFalse(cp_roundtrip.openpilotLongitudinalControl)
      self.assertFalse(cp_roundtrip.alphaLongitudinalAvailable)
      self.assertTrue(cp_roundtrip.pcmCruise)
      self.assertEqual(can_t3.pt, offset + 0)
      self.assertEqual(can_t3.alt, offset + 1)
      self.assertEqual(can_t3.cam, offset + 2)
      self.assertEqual(can_t3.radar, offset + 1)
      self.assertEqual(can_t3.bsm, offset + 1)
      self.assertIn(can_t3.ext % 4, (0, 2))

      fp_t5 = gen_empty_fingerprint()
      fp_t5[offset + 0] = {a: 8 for a in self.CAM_BASE + self.RADAR_BASE}
      fp_t5[offset + 2] = {a: 8 for a in self.PT_BASE}
      cp_t5 = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_t5, [], alpha_long=False, is_release=True, docs=False)
      can_t5 = CanBus(cp_t5.as_reader())
      self.assertEqual((can_t5.pt, can_t5.cam, can_t5.radar, can_t5.bsm), (offset + 2, offset + 0, offset + 0, None))
      self.assertFalse(bool(cp_t5.flags & VolkswagenFlags.HAS_BSM))

    # T1 with live 0x122 on Bus 0 without UDS silence MUST disarm LONG_CONTROL even when alpha_long=True
    fp_t1 = gen_empty_fingerprint()
    fp_t1[0] = {a: 8 for a in self.PT_BASE + self.RADAR_BASE}
    fp_t1[2] = {a: 8 for a in self.CAM_BASE}
    cp_t1 = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_t1, [], alpha_long=True, is_release=False, docs=False)
    self.assertFalse(cp_t1.openpilotLongitudinalControl)
    self.assertTrue(cp_t1.pcmCruise)
    self.assertFalse(cp_t1.alphaLongitudinalAvailable)
    self.assertEqual(cp_t1.safetyConfigs[-1].safetyParam & VolkswagenSafetyFlags.LONG_CONTROL.value, 0)


class TestAudiQ3Tier1LongitudinalCoSim(unittest.TestCase):
  """F5: Closed-loop Tier 1 ACC_06/07/02, gas override, HMS 1->3->4, Virtual Cockpit HUD, and CFFI libsafety."""

  def _make_tier1_cp(self, topo_name: str) -> tuple[structs.CarParams, MQBCanPlant]:
    fp = gen_empty_fingerprint()
    pt = [0x040, 0x086, 0x09F, 0x0AD, 0x0B2, 0x0FD, 0x106, 0x120, 0x121, 0x12B, 0x3BE, 0x6B8]
    cam = [0x126, 0x397]
    rad = [0x117, 0x122, 0x12E, 0x2A9, 0x30C]

    if topo_name == "T2":
      fp[0] = {a: 8 for a in pt}
      fp[2] = {a: 8 for a in cam + rad}
      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
    elif topo_name == "T3":
      fp[0] = {a: 8 for a in pt}
      fp[1] = {a: 8 for a in rad + [0x30F]}
      fp[2] = {a: 8 for a in cam}
      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=1, bsm_bus=1)
    elif topo_name == "T4":
      fp[0] = {a: 8 for a in pt}
      fp[1] = {0x040: 8, 0x086: 8, 0x0B2: 8, 0x0FD: 8}
      fp[2] = {a: 8 for a in cam + rad}
      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
    elif topo_name == "T5":
      fp[0] = {a: 8 for a in cam + rad}
      fp[2] = {a: 8 for a in pt}
      plant = MQBCanPlant(pt_bus=2, cam_bus=0, radar_bus=0)
    elif topo_name == "T_RADARLESS":
      fp[0] = {a: 8 for a in pt}
      fp[2] = {a: 8 for a in cam}
      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=None)
    else:
      raise ValueError(topo_name)

    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=False, docs=False)
    return CP, plant

  def test_packaged_firmware_accepts_only_upstream_j533_routing(self):
    for name in ("T2", "T3", "T4", "T5", "T_RADARLESS"):
      with self.subTest(name=name):
        cp, _ = self._make_tier1_cp(name)
        ci = CarInterface(cp)
        apply_q3_j533_firmware_limits(ci.CP)
        if name in ("T2", "T4"):
          self.assertFalse(cp.dashcamOnly)
          self.assertTrue(cp.openpilotLongitudinalControl)
          self.assertEqual(cp.safetyConfigs[0].safetyParam, int(VolkswagenSafetyFlags.LONG_CONTROL))
        else:
          self.assertTrue(cp.passive)
          self.assertTrue(cp.dashcamOnly)
          self.assertFalse(cp.openpilotLongitudinalControl)
          self.assertEqual(cp.safetyConfigs[0].safetyModel, structs.CarParams.SafetyModel.noOutput)
          cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
          self.assertEqual(ci.CC.update(cc, ci.CS, 0)[1], [])

    cp, _ = self._make_tier1_cp("T2")
    cp.safetyConfigs[0].safetyParam |= 0x40
    apply_q3_j533_firmware_limits(cp)
    self.assertTrue(cp.passive)

  def test_all_tier1_topologies_closed_loop_with_libsafety(self):
    for topo_name in ("T2", "T3", "T4", "T5", "T_RADARLESS"):
      with self.subTest(topology=topo_name):
        CP, plant = self._make_tier1_cp(topo_name)
        CI = CarInterface(CP)
        if topo_name == "T_RADARLESS":
          self.assertFalse(CP.openpilotLongitudinalControl)
          self.assertTrue(CP.dashcamOnly)
          cc = structs.CarControl(enabled=True, latActive=True, longActive=True).as_reader()
          for step in range(100):
            ts = (step + 1) * 10_000_000
            CI.update([(ts, plant.step_frames())])
            _, sends = CI.apply(cc, ts)
            self.assertEqual(sends, [])
          continue
        self.assertTrue(CP.openpilotLongitudinalControl)
        safety = _init_libsafety(CP)
        self.assertFalse(safety.get_controls_allowed())

        can_bus = CanBus(CP)
        tx_parser = CANParser(
          "vw_mqb",
          [("ACC_06", float("nan")), ("ACC_07", float("nan")), ("ACC_02", float("nan")), ("HCA_01", float("nan"))],
          can_bus.pt,
        )

        acc_06_cnt = 0
        acc_07_cnt = 0
        acc_02_cnt = 0
        now_ns = 0

        CC = structs.CarControl()
        CC.enabled = True
        CC.latActive = True
        CC.longActive = True
        CC.actuators.accel = -1.25
        CC.actuators.torque = 0.4
        CC.actuators.longControlState = LongCtrlState.pid
        CC.hudControl.setSpeed = 25.0
        CC.hudControl.leadVisible = True
        CC.hudControl.leadDistanceBars = 2
        CC_reader = CC.as_reader()

        for step in range(100):  # 1.0s at 100Hz
          rx_frames = plant.step_frames(v_kph=60.0, tsk_status=2, gra_set=12 <= step < 18, kbi_variante=1)
          safety.set_timer(step * 10_000)
          for msg in rx_frames:
            pkt = libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)
            self.assertEqual(safety.safety_rx_hook(pkt), 1, f"RX hook failed on {topo_name}: {hex(msg.address)}")
            if topo_name == "T3" and msg.src == 1:
              fwd_dest = safety.safety_fwd_hook(1, msg.address)
              if msg.address in (0x122, 0x12E, 0x30C):
                self.assertEqual(fwd_dest, -1)
              elif msg.address in (0x117, 0x30F):
                self.assertEqual(fwd_dest, can_bus.pt)

          if step < 12:
            self.assertFalse(safety.get_controls_allowed())
          if step == 24:
            self.assertTrue(safety.get_controls_allowed())
          self.assertFalse(safety.get_relay_malfunction())
          CS = CI.update([(now_ns, rx_frames)])
          if step > 10:
            self.assertTrue(CS.canValid)

          _, can_sends = CI.apply(CC_reader, now_ns)
          for addr, dat, src in can_sends:
            pkt = libsafety_py.make_CANPacket(addr, src, dat)
            self.assertEqual(safety.safety_tx_hook(pkt), 1, f"TX rejected on {topo_name}: {hex(addr)} bus={src}")
            if addr == 0x122:
              acc_06_cnt += 1
            elif addr == 0x12E:
              acc_07_cnt += 1
            elif addr == 0x30C:
              acc_02_cnt += 1

          tx_parser.update([(now_ns, can_sends)])
          now_ns += int(DT_CTRL * 1e9)

        self.assertEqual(acc_06_cnt, 50)
        self.assertEqual(acc_07_cnt, 50)
        self.assertIn(acc_02_cnt, (16, 17))
        self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], -1.25, places=3)
        self.assertAlmostEqual(tx_parser.vl["ACC_07"]["ACC_Folgebeschl"], 3.02, places=2)
        self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Typ"]), 2)
        self.assertEqual(int(tx_parser.vl["ACC_02"]["ACC_Abstandsindex"]), 512)
        self.assertEqual(int(tx_parser.vl["ACC_02"]["ACC_Relevantes_Objekt"]), 1)

  def test_gas_override_and_standstill_hms_1_3_4_and_analog_cluster(self):
    CP, plant = self._make_tier1_cp("T2")
    CI = CarInterface(CP)
    safety = _init_libsafety(CP)
    self.assertFalse(safety.get_controls_allowed())
    tx_parser = CANParser(
      "vw_mqb",
      [("ACC_06", float("nan")), ("ACC_07", float("nan")), ("ACC_02", float("nan"))],
      0,
    )
    now_ns = 0

    sim_step = 0

    def step_sim(cc_obj, **plant_kwargs):
      nonlocal now_ns, sim_step
      safety.set_timer(sim_step * 10_000)
      sim_step += 1
      rx = plant.step_frames(**plant_kwargs)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(cc_obj.as_reader(), now_ns)
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1, f"TX rejected: {hex(addr)}")
      tx_parser.update([(now_ns, sends)])
      now_ns += int(DT_CTRL * 1e9)
      return sends

    # Warm up CANParser lazy message registration while disengaged, then test same-tick gas override!
    CC_warmup = structs.CarControl(enabled=False, latActive=False, longActive=False)
    for tick in range(24):
      step_sim(CC_warmup, v_kph=40.0, tsk_status=3, gra_set=12 <= tick < 18, gas_raw=0.0, kbi_variante=0)
    self.assertTrue(safety.get_controls_allowed())

    # 1. Same-tick gas pedal override while CC.longActive is still True -> sends 3.01 inactive accel, 0 Panda faults
    CC = structs.CarControl(enabled=True, latActive=True, longActive=True)
    CC.actuators.accel = 1.5
    CC.actuators.longControlState = LongCtrlState.pid
    CC.hudControl.leadVisible = True
    CC.hudControl.setSpeed = 20.0
    for _ in range(6):
      step_sim(CC, v_kph=40.0, tsk_status=3, gas_raw=35.0, kbi_variante=0)
    self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], 3.01, places=2)
    self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Status_ACC"]), 4)
    self.assertEqual(int(tx_parser.vl["ACC_02"]["ACC_Abstandsindex"]), 8)

    # Require a new driver action after a pedal takeover.
    for tick in range(12):
      step_sim(CC, v_kph=2.0, tsk_status=3, gra_set=3 <= tick < 8, gas_raw=0.0, kbi_variante=1)
    self.assertTrue(safety.get_controls_allowed())

    # 2. Red-light stopping before ESP hold latches -> HMS = 1, ACC_Anhalten = 1
    CC.actuators.accel = -0.8
    CC.actuators.longControlState = LongCtrlState.stopping
    for _ in range(4):
      step_sim(CC, v_kph=2.0, tsk_status=3, gas_raw=0.0, esp_hold=False, kbi_variante=1)
    self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Anhalten"]), 1)
    self.assertEqual(int(tx_parser.vl["ACC_07"]["ACC_Anhalten"]), 1)
    self.assertEqual(int(tx_parser.vl["ACC_07"]["ACC_Anforderung_HMS"]), 1)
    self.assertAlmostEqual(tx_parser.vl["ACC_07"]["ACC_Anhalteweg"], 0.3, places=2)

    # 3. ESP_21.ESP_Haltebestaetigung latches 1 -> HMS transitions 1 -> 3
    for _ in range(4):
      step_sim(CC, v_kph=0.0, tsk_status=3, gas_raw=0.0, esp_hold=True, kbi_variante=1)
    self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Anhalten"]), 1)
    self.assertEqual(int(tx_parser.vl["ACC_07"]["ACC_Anforderung_HMS"]), 3)

    # 4. Green-light launch (both LongCtrlState.starting and LongCtrlState.pid from hold) -> HMS = 4, ACC_Anfahren = 1
    for launch_state in (LongCtrlState.starting, LongCtrlState.pid):
      CC.actuators.accel = 1.2
      CC.actuators.longControlState = launch_state
      for _ in range(2):
        step_sim(CC, v_kph=0.0, tsk_status=3, gas_raw=0.0, esp_hold=True, kbi_variante=1)
      self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Anfahren"]), 1)
      self.assertEqual(int(tx_parser.vl["ACC_06"]["ACC_Anhalten"]), 0)
      self.assertEqual(int(tx_parser.vl["ACC_07"]["ACC_Anfahren"]), 1)
      self.assertEqual(int(tx_parser.vl["ACC_07"]["ACC_Anforderung_HMS"]), 4)

  def _run_op_long_disengage_case(self, topo_name: str, alka_env: str) -> None:
    with patch.dict(os.environ, {"AUDI_Q3_ALWAYS_ON_LATERAL": alka_env}):
      CP, plant = self._make_tier1_cp(topo_name)
    CI = CarInterface(CP)
    safety = _init_libsafety(CP)
    self.assertFalse(safety.get_controls_allowed())
    pt_bus = CanBus(CP).pt
    tx_parser = CANParser("vw_mqb", [("ACC_06", float("nan"))], pt_bus)
    now_ns = 10_000_000

    cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
    cc.actuators.accel = -0.8
    cc.actuators.torque = 0.5
    cc.actuators.longControlState = LongCtrlState.pid

    def run_tick(rx_list, cc_msg=cc, call_tick=False):
      nonlocal now_ns
      safety.set_timer((now_ns // 1000) & 0xFFFFFFFF)
      for m in rx_list:
        safety.safety_rx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat))
      if call_tick:
        safety.safety_tick()
      cs_out = CI.update([(now_ns, rx_list)])
      _, sends = CI.apply(cc_msg.as_reader(), now_ns)
      for a, d, b in sends:
        self.assertEqual(
          safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b, d)),
          1,
          f"CFFI TX rejection on {topo_name} alka={alka_env} addr={hex(a)} canValid={cs_out.canValid}",
        )
      tx_parser.update([(now_ns, sends)])
      now_ns += int(DT_CTRL * 1e9)
      return cs_out, sends

    # A command alone cannot authorize acceleration; the driver must engage after inputs settle.
    for tick in range(26):
      run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_set=12 <= tick < 18, steer_angle_deg=15.0))
      if tick == 10:
        self.assertFalse(safety.get_controls_allowed())
        self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], 3.01, places=2)
    self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], -0.8, places=2)

    # 2. Single corrupted CRC-8H2F frame on 0x09F (LH_EPS_03) while CC.longActive stays True:
    #    CS.canValid stays True, Panda clears controls_allowed -> 0 CFFI rejections across 10 subsequent frames!
    rx0 = plant.step_frames(v_kph=60.0, tsk_status=3, steer_angle_deg=15.0)
    eps_m = [m for m in rx0 if m.address == 0x09F][0]
    bad_eps = CanData(0x09F, bytes([eps_m.dat[0] ^ 0xFF]) + eps_m.dat[1:], pt_bus)
    cs_bad, _ = run_tick([m for m in rx0 if m.address != 0x09F] + [bad_eps])
    self.assertTrue(cs_bad.canValid)
    self.assertFalse(safety.get_controls_allowed())
    for _ in range(10):
      run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, steer_angle_deg=15.0))
    self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], 3.01, places=2)

    # 3. GRA_ACC_01 Set falling edge (1 -> 0) re-engages both Panda and Python -> active accel -0.8 restored!
    for _ in range(4):
      run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_set=True))
    for _ in range(6):
      run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_set=False))
    self.assertTrue(safety.get_controls_allowed())
    self.assertAlmostEqual(tx_parser.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], -0.8, places=2)

    # 4. Same-tick ALKA brake tap, stalk cancel, TSK_Status 0/1/6/7, and >1.0s single-msg lag + safety_tick()
    for event in ("brake", "cancel", "tsk_off", "tsk_fault", "lag"):
      for _ in range(10):
        run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, brake_pressed=False))
      for _ in range(4):
        run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_resume=True))
      for _ in range(4):
        run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_resume=False))
      self.assertTrue(safety.get_controls_allowed())

      if event == "brake":
        for _ in range(4):
          run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, brake_pressed=True))
      elif event == "cancel":
        for _ in range(4):
          run_tick(plant.step_frames(v_kph=60.0, tsk_status=3, gra_cancel=True))
      elif event == "tsk_off":
        for _ in range(4):
          run_tick(plant.step_frames(v_kph=60.0, tsk_status=1))
      elif event == "tsk_fault":
        for _ in range(4):
          run_tick(plant.step_frames(v_kph=60.0, tsk_status=6))
      elif event == "lag":
        for k in range(110):
          rx_lag = [m for m in plant.step_frames(v_kph=60.0, tsk_status=3) if m.address != 0x3BE]
          run_tick(rx_lag, call_tick=(k in (50, 102, 108)))

    # 5. Randomized 400-step OP-Long fault-injection CFFI fuzzing (bad CRC, counter jumps, lag, brake, cancel, Set/Resume)
    rng = random.Random(20240901 + (1 if alka_env == "1" else 2) + pt_bus)
    for k in range(400):
      tsk_val = rng.choice((0, 1, 2, 3, 3, 3, 4, 6))
      brk_val = rng.random() < 0.15
      gas_val = 25.0 if rng.random() < 0.15 else 0.0
      can_val = rng.random() < 0.10
      set_val = rng.random() < 0.20
      res_val = rng.random() < 0.20
      v_val = rng.choice((0.0, 45.0, 80.0))
      rx_f = plant.step_frames(
        v_kph=v_val,
        tsk_status=tsk_val,
        brake_pressed=brk_val,
        gas_raw=gas_val,
        gra_cancel=can_val,
        gra_set=set_val,
        gra_resume=res_val,
        steer_angle_deg=rng.uniform(-40.0, 40.0),
      )
      if rng.random() < 0.12 and rx_f:
        corrupt_addr = rng.choice((0x09F, 0x106, 0x120, 0x121, 0x12B))
        rx_f = [
          CanData(m.address, bytes([m.dat[0] ^ 0xFF]) + m.dat[1:], m.src)
          if (m.src == pt_bus and m.address == corrupt_addr) else m
          for m in rx_f
        ]
      cc_rand = structs.CarControl(
        enabled=rng.choice((True, True, False)),
        latActive=rng.choice((True, False)),
        longActive=rng.choice((True, True, False)),
        actuators=structs.CarControl.Actuators(
          accel=rng.uniform(-3.5, 2.0),
          torque=rng.uniform(-1.0, 1.0),
          longControlState=LongCtrlState.pid,
        ),
      )
      run_tick(rx_f, cc_msg=cc_rand, call_tick=(k % 25 == 0))

  def test_op_long_rx_disengage_bad_crc_lag_and_reengage_cffi(self):
    for topo_name, alka_env in (("T2", "1"), ("T2", "0"), ("T5", "1")):
      with self.subTest(topology=topo_name, alka=alka_env):
        self._run_op_long_disengage_case(topo_name, alka_env)


class TestAudiQ3FactoryRadar(unittest.TestCase):
  def _camera_config(self, pt_bus=0, radar_present=True):
    fp = gen_empty_fingerprint()
    fp[pt_bus] = dict.fromkeys(TestAudiQ3HarnessTopologyEngine.PT_BASE, 8)
    fp[2 - pt_bus] = dict.fromkeys(TestAudiQ3HarnessTopologyEngine.CAM_BASE, 8)
    if radar_present:
      fp[pt_bus][0x122] = 8
    with patch.dict(os.environ, {"AUDI_Q3_HARNESS_MODE": "3", "AUDI_Q3_UDS_OPT_IN": "1", "AUDI_Q3_UDS_SILENCED": "1"}):
      return CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], True, True, False)

  def test_disable_ecu_vw_rx_offset_0x6a_and_nrc_rejection(self):
    tx_log: list[CanData] = []
    rx_queue: list[list[CanData]] = []

    def can_send(msgs):
      for m in msgs:
        tx_log.append(m)
        if m.address == 0x757 and m.dat.startswith(b"\x02\x10\x03"):
          # Wrong default offset 0x75F must be ignored; 0x7C1 (0x757 + 0x6a) must be accepted
          rx_queue.append([
            CanData(0x75F, b"\x06\x50\x03\x00\x32\x01\xf4\x00", 0),
            CanData(0x7C1, b"\x06\x50\x03\x00\x32\x01\xf4\x00", 0),
          ])

    def can_recv(wait_for_one=False):
      if rx_queue:
        return [rx_queue.pop(0)]
      return []

    ok = disable_ecu(can_recv, can_send, bus=0, addr=0x757, rx_offset=VOLKSWAGEN_RX_OFFSET, retry=2)
    self.assertTrue(ok)
    self.assertGreaterEqual(len(tx_log), 2)
    self.assertEqual(tx_log[0].address, 0x757)
    self.assertTrue(tx_log[0].dat.startswith(b"\x02\x10\x03"))
    self.assertTrue(any(m.address == 0x757 and m.dat.startswith(b"\x03\x28\x83\x01") for m in tx_log))

    # Defect #4: UDS Negative Response 0x7F 0x28 0x22 on 0x7C1 MUST fail disable_ecu after retries
    nrc_rx: list[list[CanData]] = []

    def nrc_send(msgs):
      for m in msgs:
        if m.address == 0x757 and m.dat.startswith(b"\x02\x10\x03"):
          nrc_rx.append([CanData(0x7C1, b"\x06\x50\x03\x00\x32\x01\xf4\x00", 0)])
        elif m.address == 0x757 and m.dat.startswith(b"\x03\x28\x83\x01"):
          nrc_rx.append([CanData(0x7C1, b"\x03\x7f\x28\x22\x00\x00\x00\x00", 0)])

    ok_nrc = disable_ecu(
      lambda wait_for_one=False: [nrc_rx.pop(0)] if nrc_rx else [],
      nrc_send,
      bus=0,
      addr=0x757,
      rx_offset=VOLKSWAGEN_RX_OFFSET,
      timeout=0.02,
      retry=2,
    )
    self.assertFalse(ok_nrc)

    # ResponsePending (0x7F 0x28 0x78) followed by explicit positive response (0x68 0x83) MUST succeed
    pos_rx: list[list[CanData]] = []

    def pos_send(msgs):
      for m in msgs:
        if m.address == 0x757 and m.dat.startswith(b"\x02\x10\x03"):
          pos_rx.append([CanData(0x7C1, b"\x06\x50\x03\x00\x32\x01\xf4\x00", 0)])
        elif m.address == 0x757 and m.dat.startswith(b"\x03\x28\x83\x01"):
          pos_rx.append([CanData(0x7C1, b"\x03\x7f\x28\x78\x00\x00\x00\x00", 0)])
          pos_rx.append([CanData(0x7C1, b"\x02\x68\x83\x00\x00\x00\x00\x00", 0)])

    ok_pos = disable_ecu(
      lambda wait_for_one=False: [pos_rx.pop(0)] if pos_rx else [],
      pos_send,
      bus=0,
      addr=0x757,
      rx_offset=VOLKSWAGEN_RX_OFFSET,
      timeout=0.02,
      retry=2,
    )
    self.assertTrue(ok_pos)

  def test_cached_opt_in_cannot_promote_camera_harness(self):
    for radar_present in (False, True):
      with self.subTest(radar_present=radar_present):
        cp = self._camera_config(radar_present=radar_present)
        self.assertTrue(cp.pcmCruise)
        self.assertFalse(cp.openpilotLongitudinalControl)
        self.assertEqual(cp.dashcamOnly, not radar_present)
        self.assertEqual(cp.safetyConfigs[-1].safetyParam & VolkswagenSafetyFlags.LONG_CONTROL, 0)

  def test_radar_return_after_passive_start_cannot_activate_outputs(self):
    for pt in (0, 2):
      with self.subTest(pt=pt):
        ci = CarInterface(self._camera_config(pt_bus=pt, radar_present=False))
        cc = structs.CarControl(enabled=True, latActive=True, longActive=True).as_reader()
        plant = MQBCanPlant(pt_bus=pt, cam_bus=2 - pt, radar_bus=pt)
        for frame in range(60):
          ts = (frame + 1) * 10_000_000
          ci.update([(ts, plant.step_frames())])
          _, sends = ci.apply(cc, ts)
          self.assertEqual(sends, [])
        self.assertTrue(ci.CP.dashcamOnly)
        self.assertTrue(ci.CP.pcmCruise)

  def test_radar_startup_and_shutdown_never_access_vehicle_diagnostics(self):
    for speed in (0.0, 50.0):
      with self.subTest(speed=speed):
        cp = self._camera_config()
        ci = CarInterface(cp)
        plant = MQBCanPlant(radar_bus=0)
        for frame in range(30):
          ts = (frame + 1) * 10_000_000
          rx = plant.step_frames(v_kph=speed)
          ci.update([(ts, rx[:4]), (ts + 1, rx[4:])])
        def unexpected_io(*args, **kwargs):
          self.fail("Startup or shutdown attempted vehicle I/O")
        for _ in range(2):
          ci.init(cp, unexpected_io, unexpected_io)
          ci.deinit(cp, unexpected_io, unexpected_io)
          self.assertTrue(cp.pcmCruise)
          self.assertFalse(cp.openpilotLongitudinalControl)

  def test_stock_acc_receives_factory_braking_and_withholds_speed_buttons(self):
    ci = CarInterface(self._camera_config())
    plant = MQBCanPlant(radar_bus=0)
    cc = structs.CarControl(enabled=True, latActive=True)
    cc.hudControl.setSpeed = 30.0
    cc.cruiseControl.resume = True
    for tick in range(100):
      ts = (tick + 1) * 10_000_000
      braking = 24 <= tick < 52
      rx = plant.step_frames(tsk_status=2 if tick < 12 else 3, factory_aeb=braking)
      if tick >= 64:
        # Messages on another bus do not prove the configured radar is healthy.
        rx = [CanData(m.address, m.dat, 2 if m.address == 0x117 else m.src) for m in rx]
      cs = ci.update([(ts, rx)])
      _, sends = ci.apply(cc.as_reader(), ts)
      self.assertEqual(cs.stockAeb, braking)
      self.assertFalse(any(addr in (0x117, 0x2a9, 0x757, 0x122, 0x12e, 0x30c) for addr, _, _ in sends))
      if braking or tick >= 86:
        self.assertFalse(any(addr == 0x12b for addr, _, _ in sends))
      if tick >= 86:
        self.assertFalse(ci.CS.q3_radar_ready)

  def test_longitudinal_commands_yield_to_factory_braking_or_missing_status(self):
    cp, plant = TestAudiQ3Tier1LongitudinalCoSim()._make_tier1_cp("T2")
    ci = CarInterface(cp)
    safety = _init_libsafety(cp)
    decoder = CANParser("vw_mqb", [("ACC_06", float("nan"))], CanBus(cp).pt)
    cc = structs.CarControl(enabled=True, longActive=True)
    cc.actuators.accel = 1.0
    cc.actuators.longControlState = LongCtrlState.pid
    for tick in range(110):
      ts = (tick + 1) * 10_000_000
      safety.set_timer(ts // 1000)
      braking = 34 <= tick < 56
      rx = plant.step_frames(gra_set=12 <= tick < 18, factory_aeb=braking)
      if tick >= 68:
        rx = [m for m in rx if m.address != 0x117]
      for msg in rx:
        self.assertTrue(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)))
      cs = ci.update([(ts, rx)])
      cc.enabled = not (58 <= tick < 62)
      cc.cruiseControl.cancel = 62 <= tick < 66
      _, sends = ci.apply(cc.as_reader(), ts)
      self.assertFalse(any(addr in (0x117, 0x2a9, 0x757) for addr, _, _ in sends))
      for addr, dat, src in sends:
        self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
      decoder.update([(ts, sends)])
      if tick >= 24 and tick % 2 == 0:
        self.assertEqual(cs.stockAeb, braking)
        if braking or not cc.enabled or cc.cruiseControl.cancel or tick >= 90:
          self.assertAlmostEqual(decoder.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], 3.01, places=2)
        elif tick < 34:
          self.assertAlmostEqual(decoder.vl["ACC_06"]["ACC_Sollbeschleunigung_02"], 1.0, places=2)


class TestAudiQ3Tier3SmartGraFallback(unittest.TestCase):
  """F7: Tier 3 counter-synced GRA_ACC_01 speed modulation, >=30 km/h floor, S&G resume, and CFFI safety."""

  def _make_tier3_setup(self):
    fp = gen_empty_fingerprint()
    fp[0] = {a: 8 for a in (0x086, 0x09F, 0x0AD, 0x0B2, 0x0FD, 0x106, 0x117, 0x120, 0x121, 0x122, 0x12B, 0x30C, 0x3BE)}
    fp[2] = {0x126: 8, 0x397: 8}
    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)
    self.assertTrue(CP.pcmCruise)
    self.assertFalse(CP.openpilotLongitudinalControl)
    CI = CarInterface(CP)
    safety = _init_libsafety(CP)
    plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=0)
    gra_parser = CANParser("vw_mqb", [("GRA_ACC_01", float("nan"))], 0)
    return CP, CI, safety, plant, gra_parser

  def test_gra_speed_pulses_coarse_fine_and_30kph_floor(self):
    _, CI, safety, plant, gra_parser = self._make_tier3_setup()
    now_ns = 0

    def run_steps(n_steps: int, set_kph: float, stock_kph: float):
      nonlocal now_ns
      gra_events = []
      CC = structs.CarControl(enabled=True, latActive=True, longActive=False)
      CC.hudControl.setSpeed = set_kph * CV.KPH_TO_MS
      CC_reader = CC.as_reader()

      for _ in range(n_steps):
        rx = plant.step_frames(v_kph=stock_kph, tsk_status=3, stock_cruise_kph=stock_kph)
        stock_gra = [m for m in rx if m.address == 0x12B]
        for msg in rx:
          self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
        CI.update([(now_ns, rx)])
        stock_cnt = int(CI.CS.gra_stock_values["COUNTER"])
        _, sends = CI.apply(CC_reader, now_ns)
        for msg in sends:
          addr, dat, src = msg
          self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
          if addr == 0x12B:
            self.assertIn(src % 4, (0, 2))
            gra_parser.update([(now_ns, [msg])])
            gra_events.append((
              stock_cnt,
              int(gra_parser.vl["GRA_ACC_01"]["COUNTER"]),
              int(gra_parser.vl["GRA_ACC_01"]["GRA_Tip_Hoch"]),
              int(gra_parser.vl["GRA_ACC_01"]["GRA_Tip_Runter"]),
              int(gra_parser.vl["GRA_ACC_01"]["GRA_Tip_Stufe_2"]),
            ))
        now_ns += int(DT_CTRL * 1e9)
        _ = stock_gra
      return gra_events

    # Warm up CANParser (multiple of 6 steps to align with 16.7Hz ACC_02) so CS.canValid is True
    for _ in range(18):
      rx_w = plant.step_frames(v_kph=80.0, tsk_status=3, stock_cruise_kph=80.0)
      for msg in rx_w:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      cs_w = CI.update([(now_ns, rx_w)])
      now_ns += int(DT_CTRL * 1e9)
    self.assertTrue(cs_w.canValid)

    # Coarse -10 km/h (80 -> 55 km/h)
    ev_down10 = run_steps(18, set_kph=55.0, stock_kph=80.0)
    self.assertGreaterEqual(len(ev_down10), 2)
    for stock_cnt, tx_cnt, hoch, runter, stufe2 in ev_down10:
      self.assertEqual(tx_cnt, (stock_cnt + 1) % 16)
      self.assertEqual((hoch, runter, stufe2), (0, 1, 1))

    # Fine -1 km/h (60 -> 55 km/h)
    ev_down1 = run_steps(30, set_kph=55.0, stock_kph=60.0)
    self.assertTrue(any((h, r, s) == (0, 1, 0) for _, _, h, r, s in ev_down1))

    # Coarse +10 km/h (55 -> 80 km/h)
    ev_up10 = run_steps(30, set_kph=80.0, stock_kph=55.0)
    self.assertTrue(any((h, r, s) == (1, 0, 1) for _, _, h, r, s in ev_up10))

    # Fine +1 km/h (75 -> 80 km/h)
    ev_up1 = run_steps(30, set_kph=80.0, stock_kph=75.0)
    self.assertTrue(any((h, r, s) == (1, 0, 0) for _, _, h, r, s in ev_up1))

    # 30 km/h floor: commanding 20 km/h when stock is already at 30 km/h sends ZERO decel pulses
    ev_floor = run_steps(20, set_kph=20.0, stock_kph=30.0)
    self.assertEqual(ev_floor, [])

    # At 35 km/h commanding 15 km/h clamps target to 30 km/h -> fine -1 km/h (NOT -10 km/h!)
    ev_clamp = run_steps(30, set_kph=15.0, stock_kph=35.0)
    self.assertTrue(len(ev_clamp) > 0)
    self.assertTrue(all((h, r, s) == (0, 1, 0) for _, _, h, r, s in ev_clamp))

  def test_sng_resume_and_strict_controls_disallowed_gating(self):
    _, CI, safety, plant, gra_parser = self._make_tier3_setup()
    now_ns = 10_000_000

    # 1. Disengaged (TSK_Status=2 -> controls_allowed=False) OR CC.enabled=False OR brakePressed=True:
    #    data[2] & 0x9U MUST NEVER be transmitted!
    for tsk_status, cc_enabled, brake in ((2, True, False), (3, False, False), (3, True, True)):
      CC = structs.CarControl(enabled=cc_enabled, cruiseControl=structs.CarControl.CruiseControl(resume=True))
      for _ in range(15):
        rx = plant.step_frames(v_kph=0.0, tsk_status=tsk_status, brake_pressed=brake, esp_hold=True)
        for msg in rx:
          self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
        CI.update([(now_ns, rx)])
        _, sends = CI.apply(CC.as_reader(), now_ns)
        for addr, dat, src in sends:
          if addr == 0x12B:
            self.assertEqual(dat[2] & 0x09, 0)
          self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
        now_ns += int(DT_CTRL * 1e9)

    # Reset TSK_Status=2 with brake released so TSK_Status 2 -> 3 triggers controls_allowed rising edge
    for _ in range(4):
      rx_reset = plant.step_frames(v_kph=0.0, tsk_status=2, brake_pressed=False, esp_hold=True)
      for msg in rx_reset:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx_reset)])
      now_ns += int(DT_CTRL * 1e9)

    # 2. Engaged S&G standstill (TSK_Status=3, brake=False, esp_hold=True, CC.enabled=True) -> clean resume pulse!
    resume_pulses = 0
    CC = structs.CarControl(enabled=True, cruiseControl=structs.CarControl.CruiseControl(resume=True))
    for _ in range(20):
      rx = plant.step_frames(v_kph=0.0, tsk_status=3, brake_pressed=False, esp_hold=True)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      if plant.step_idx % 2 == 1:
        self.assertTrue(safety.get_controls_allowed())
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC.as_reader(), now_ns)
      for msg in sends:
        addr, dat, src = msg
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
        if addr == 0x12B:
          gra_parser.update([(now_ns, [msg])])
          if int(gra_parser.vl["GRA_ACC_01"]["GRA_Tip_Wiederaufnahme"]) == 1:
            resume_pulses += 1
      now_ns += int(DT_CTRL * 1e9)

    self.assertGreaterEqual(resume_pulses, 2)

    # 3. Defect #3: Brake tap + release while TSK_Status stays 3, stalk cancel (GRA_Abbrechen=1),
    #    and driver gas override (gasPressed=True) -> 0 CFFI TX rejections and 0 pulses under gas override!
    for _ in range(6):
      rx = plant.step_frames(v_kph=0.0, tsk_status=3, brake_pressed=True, esp_hold=True)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC.as_reader(), now_ns)
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
      now_ns += int(DT_CTRL * 1e9)

    for _ in range(10):
      rx = plant.step_frames(v_kph=0.0, tsk_status=3, brake_pressed=False, esp_hold=True)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      self.assertFalse(safety.get_controls_allowed())
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC.as_reader(), now_ns)
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
        if addr == 0x12B:
          self.assertEqual(dat[2] & 0x09, 0)
      now_ns += int(DT_CTRL * 1e9)

    # Re-engage TSK 2 -> 3, then test stalk cancel GRA_Abbrechen=1 while TSK_Status=3
    for st in (2, 2, 3, 3):
      rx = plant.step_frames(v_kph=60.0, tsk_status=st, stock_cruise_kph=80.0)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      now_ns += int(DT_CTRL * 1e9)
    self.assertTrue(safety.get_controls_allowed())

    for _ in range(6):
      rx = plant.step_frames(v_kph=60.0, tsk_status=3, gra_cancel=True, stock_cruise_kph=80.0)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC.as_reader(), now_ns)
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
      now_ns += int(DT_CTRL * 1e9)

    # Re-engage TSK 2 -> 4 (driver gas override), verify zero speed-step or resume GRA_ACC_01 frames sent
    for st in (2, 2, 4, 4):
      rx = plant.step_frames(v_kph=60.0, tsk_status=st, gas_raw=25.0, stock_cruise_kph=80.0)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      now_ns += int(DT_CTRL * 1e9)

    CC_gas = structs.CarControl(
      enabled=True,
      latActive=True,
      cruiseControl=structs.CarControl.CruiseControl(resume=True),
      hudControl=structs.CarControl.HUDControl(setSpeed=50.0 * CV.KPH_TO_MS),
    )
    for _ in range(15):
      rx = plant.step_frames(v_kph=60.0, tsk_status=4, gas_raw=25.0, stock_cruise_kph=80.0)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC_gas.as_reader(), now_ns)
      self.assertFalse(any(addr == 0x12B for addr, _, _ in sends))
      now_ns += int(DT_CTRL * 1e9)

  def test_tier3_randomized_600_step_cffi_libsafety_fuzz_zero_rejections(self):
    _, CI, safety, plant, _ = self._make_tier3_setup()
    rng = random.Random(20240303)
    now_ns = 10_000_000

    for step in range(600):
      safety.set_timer(step * 10_000)
      tsk = rng.choice((0, 1, 2, 3, 3, 3, 4, 5, 6))
      brk = rng.random() < 0.22
      gas = 30.0 if rng.random() < 0.20 else 0.0
      gra_cancel = rng.random() < 0.12
      v_kph = rng.choice((0.0, 0.0, 35.0, 75.0))
      rx = plant.step_frames(
        v_kph=v_kph,
        tsk_status=tsk,
        brake_pressed=brk,
        gas_raw=gas,
        gra_cancel=gra_cancel,
        esp_hold=(v_kph == 0.0),
        stock_cruise_kph=rng.choice((30.0, 55.0, 85.0)),
      )
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)

      CI.update([(now_ns, rx)])
      cc = structs.CarControl(
        enabled=rng.choice((True, True, False)),
        latActive=rng.choice((True, False)),
        actuators=structs.CarControl.Actuators(torque=rng.uniform(-1.0, 1.0)),
        cruiseControl=structs.CarControl.CruiseControl(
          resume=rng.choice((True, False)),
          cancel=rng.random() < 0.05,
        ),
        hudControl=structs.CarControl.HUDControl(setSpeed=rng.choice((0.0, 12.0, 20.0, 30.0))),
      )
      _, sends = CI.apply(cc.as_reader(), now_ns)
      for addr, dat, src in sends:
        ok = safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat))
        self.assertEqual(
          ok,
          1,
          f"CFFI TX rejection at step={step} addr={hex(addr)} ca={safety.get_controls_allowed()} dat={dat.hex()}",
        )
      now_ns += int(DT_CTRL * 1e9)

  def test_tier3_crc_fault_and_lag_safety_tick_zero_cffi_rejections(self):
    # Item 4 / Chal-1 Defect 2: bad CRC before TSK_06 2->3 + safety_tick(), >1.0s single-msg lag, and fault-injection fuzzing
    for swapped in (False, True):
      with self.subTest(swapped=swapped):
        pt_idx = 2 if swapped else 0
        cam_idx = 0 if swapped else 2
        fp = gen_empty_fingerprint()
        fp[pt_idx] = {a: 8 for a in (0x086, 0x09F, 0x0AD, 0x0B2, 0x0FD, 0x106, 0x117, 0x120, 0x121, 0x122, 0x12B, 0x30C, 0x3BE)}
        fp[cam_idx] = {0x126: 8, 0x397: 8}
        cp = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)
        ci = CarInterface(cp)
        safety = _init_libsafety(cp)
        plant = MQBCanPlant(pt_bus=pt_idx, cam_bus=cam_idx, radar_bus=pt_idx)
        now_ns = 10_000_000

        # 1. Exact repro_iter2_d2: 0x121 bad CRC preceding 0x120 (TSK_Status 2 -> 3) + safety_tick() + recovery
        for step in range(30):
          rx = plant.step_frames(v_kph=50.0, tsk_status=(2 if step < 20 else 3))
          if step == 20:
            m120 = [m for m in rx if m.address == 0x120]
            rx = [
              CanData(m.address, bytes([m.dat[0] ^ 0xFF]) + m.dat[1:], m.src)
              if (m.src == pt_idx and m.address == 0x121) else m
              for m in rx if m.address != 0x120
            ] + m120
          safety.set_timer((now_ns // 1000) & 0xFFFFFFFF)
          for m in rx:
            safety.safety_rx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat))
          if step == 20:
            safety.safety_tick()
          ci.update([(now_ns, rx)])
          cc = structs.CarControl(
            enabled=True,
            latActive=True,
            actuators=structs.CarControl.Actuators(torque=0.5),
            cruiseControl=structs.CarControl.CruiseControl(resume=True),
          )
          _, sends = ci.apply(cc.as_reader(), now_ns)
          for addr, dat, src in sends:
            self.assertEqual(
              safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)),
              1,
              f"CFFI rejected {hex(addr)} at step={step} swapped={swapped}",
            )
          now_ns += int(DT_CTRL * 1e9)

        # 2. >1.0s single-message lag (drop 0x121 for 115 steps = 1.15s) + 1Hz safety_tick() -> 0 rejections
        rng = random.Random(20241127 + pt_idx)
        for step in range(450):
          tsk = rng.choice((2, 3, 3, 4))
          brk = rng.random() < 0.15
          can_btn = rng.random() < 0.08
          rx = plant.step_frames(
            v_kph=rng.choice((0.0, 45.0, 75.0)),
            tsk_status=tsk,
            brake_pressed=brk,
            gra_cancel=can_btn,
            stock_cruise_kph=rng.choice((35.0, 65.0)),
          )
          if 50 <= step < 165:
            rx = [m for m in rx if m.address != 0x121]
          elif rng.random() < 0.12:
            bad_a = rng.choice((0x09F, 0x106, 0x120, 0x121, 0x12B))
            rx = [
              CanData(m.address, bytes([m.dat[0] ^ 0xFF]) + m.dat[1:], m.src)
              if (m.src == pt_idx and m.address == bad_a) else m
              for m in rx
            ]
          safety.set_timer((now_ns // 1000) & 0xFFFFFFFF)
          for m in rx:
            safety.safety_rx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat))
          if step % 30 == 0 or step in (152, 160):
            safety.safety_tick()
          ci.update([(now_ns, rx)])
          cc = structs.CarControl(
            enabled=rng.choice((True, True, False)),
            latActive=rng.choice((True, False)),
            actuators=structs.CarControl.Actuators(torque=rng.uniform(-1.0, 1.0)),
            cruiseControl=structs.CarControl.CruiseControl(resume=rng.choice((True, False))),
            hudControl=structs.CarControl.HUDControl(setSpeed=rng.choice((15.0, 25.0))),
          )
          _, sends = ci.apply(cc.as_reader(), now_ns)
          for addr, dat, src in sends:
            self.assertEqual(
              safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)),
              1,
              f"Tier 3 fault-injection TX rejection at step={step} addr={hex(addr)}",
            )
          now_ns += int(DT_CTRL * 1e9)


class TestAudiQ3LateralBsmFingerprinting(unittest.TestCase):
  """F8: LatControlTorque + PID fallback, ALKA, LH_EPS_03, multi-bus SWA_01, WMI/FW, and CarSelected."""

  def test_torque_controller_default_and_pid_fallback_and_min_enable_speed(self):
    CP = CarInterface.get_non_essential_params(CAR.AUDI_Q3_MK2)
    self.assertEqual(CP.minEnableSpeed, -1.0)
    self.assertTrue(CP.autoResumeSng)
    self.assertEqual(CP.lateralTuning.which(), "torque")
    self.assertAlmostEqual(CP.lateralTuning.torque.latAccelFactor, 1.4439223359448605, places=5)
    self.assertAlmostEqual(CP.lateralTuning.torque.friction, 0.1413798895978097, places=5)

    # Fallback via env var
    with patch.dict(os.environ, {"AUDI_Q3_TORQUE_CONTROLLER": "0"}):
      cp_pid = CarInterface.get_non_essential_params(CAR.AUDI_Q3_MK2)
      self.assertEqual(cp_pid.lateralTuning.which(), "pid")
      self.assertAlmostEqual(cp_pid.lateralTuning.pid.kpV[0], 0.6, places=4)
      self.assertAlmostEqual(cp_pid.lateralTuning.pid.kiV[0], 0.2, places=4)
      self.assertAlmostEqual(cp_pid.lateralTuning.pid.kf, 0.00006, places=7)

    # Fallback via Params file on disk (under PARAMS_ROOT in TMPDIR)
    with tempfile.TemporaryDirectory() as tmp_params:
      key_dir = Path(tmp_params) / "d"
      key_dir.mkdir(parents=True, exist_ok=True)
      (key_dir / "AudiQ3TorqueController").write_text("0", encoding="utf-8")
      with patch.dict(os.environ, {"PARAMS_ROOT": tmp_params}):
        cp_pid2 = CarInterface.get_non_essential_params(CAR.AUDI_Q3_MK2)
        self.assertEqual(cp_pid2.lateralTuning.which(), "pid")

  def test_cruise_standby_cannot_produce_torque_or_report_applied_torque(self):
    fp = gen_empty_fingerprint()
    fp[0] = {0x086: 8, 0x09F: 8, 0x0AD: 8, 0x0B2: 8, 0x0FD: 8, 0x106: 8, 0x120: 8, 0x121: 8, 0x12B: 8, 0x3BE: 8}
    fp[2] = {0x122: 8, 0x126: 8, 0x397: 8}
    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=False, is_release=True, docs=False)
    self.assertFalse(bool(CP.safetyConfigs[-1].safetyParam & VolkswagenSafetyFlags.ALWAYS_ON_LATERAL))
    self.assertTrue(bool(CP.flags & VolkswagenFlags.STOCK_HCA_PRESENT))

    CI = CarInterface(CP)
    safety = _init_libsafety(CP)

    # Defensive check: CI.apply BEFORE any CI.update([]) must not crash on empty eps_stock_values / gra_stock_values
    CC_init = structs.CarControl(enabled=False, latActive=False, longActive=False).as_reader()
    _, init_sends = CI.apply(CC_init, 0)
    self.assertTrue(any(addr == 0x09F and src == 2 for addr, _, src in init_sends))

    # Re-create fresh CI + safety for synchronous 100Hz ALKA closed-loop test
    CI = CarInterface(CP)
    safety = _init_libsafety(CP)

    # ALKA: TSK_Status = 2 (main switch ON, cruise NOT engaged -> controls_allowed == False), vehicle moving
    plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
    hca_parser = CANParser("vw_mqb", [("HCA_01", float("nan"))], 0)
    now_ns = 10_000_000
    last_eps_sends = []

    CC = structs.CarControl(enabled=False, latActive=True, longActive=False)
    CC.actuators.torque = 0.5  # target 150
    CC_reader = CC.as_reader()

    for step in range(40):
      safety.set_timer(step * 10_000)
      rx = plant.step_frames(v_kph=60.0, tsk_status=2, driver_torque=0.0)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      self.assertFalse(safety.get_controls_allowed())
      self.assertTrue(safety.get_acc_main_on())
      self.assertTrue(safety.get_vehicle_moving())

      CI.update([(now_ns, rx)])
      _, sends = CI.apply(CC_reader, now_ns)
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
      if any(addr == 0x09F for addr, _, _ in sends):
        last_eps_sends = sends
      hca_parser.update([(now_ns, sends)])
      now_ns += int(DT_CTRL * 1e9)

    eps_parser = CANParser("vw_mqb", [("LH_EPS_03", float("nan"))], 2)
    eps_parser.update([(now_ns, last_eps_sends)])
    applied_torque = int(hca_parser.vl["HCA_01"]["HCA_01_LM_Offset"])
    self.assertEqual(applied_torque, 0)
    self.assertEqual(eps_parser.vl["LH_EPS_03"]["EPS_Lenkmoment"], 0.0)

  def test_missing_or_stale_blindspot_message_cannot_establish_clearance(self):
    fp = gen_empty_fingerprint()
    fp[0] = dict.fromkeys(TestAudiQ3HarnessTopologyEngine.PT_BASE, 8)
    fp[2] = dict.fromkeys(TestAudiQ3HarnessTopologyEngine.CAM_BASE + [0x122, 0x30f], 8)
    cp = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], False, True, False)
    ci = CarInterface(cp)
    plant = MQBCanPlant(bsm_bus=2)
    for tick in range(125):
      ts = (tick + 1) * 10_000_000
      rx = plant.step_frames(left_bsm=tick >= 100)
      if tick < 10 or 30 <= tick < 100:
        rx = [CanData(m.address, m.dat, 1 if m.address == 0x30f else m.src) for m in rx]
      cs = ci.update([(ts, rx)])
      if tick < 10 or 80 <= tick < 100:
        self.assertFalse(cs.blindspotDataFresh)
      if 15 <= tick < 30 or tick >= 100:
        self.assertTrue(cs.blindspotDataFresh)
        self.assertEqual(cs.leftBlindspot, tick >= 100)

  def test_multi_bus_swa_01_bsm_and_absent_bsm_can_valid(self):
    for bsm_bus in (0, 1, 2, None):
      with self.subTest(bsm_bus=bsm_bus):
        fp = gen_empty_fingerprint()
        fp[0] = {0x086: 8, 0x09F: 8, 0x0AD: 8, 0x0B2: 8, 0x0FD: 8, 0x106: 8, 0x120: 8, 0x121: 8, 0x12B: 8, 0x3BE: 8}
        fp[2] = {0x122: 8, 0x126: 8, 0x397: 8}
        if bsm_bus is not None:
          fp[bsm_bus][0x30F] = 8

        CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=False, is_release=True, docs=False)
        CI = CarInterface(CP)
        plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2, bsm_bus=bsm_bus)
        now_ns = 0
        last_cs = None
        for _ in range(120):
          rx = plant.step_frames(v_kph=70.0, tsk_status=3, left_bsm=True, right_bsm=False)
          last_cs = CI.update([(now_ns, rx)])
          now_ns += int(DT_CTRL * 1e9)

        assert last_cs is not None
        self.assertTrue(last_cs.canValid)
        self.assertFalse(last_cs.canTimeout)
        if bsm_bus is not None:
          self.assertTrue(last_cs.leftBlindspot)
          self.assertFalse(last_cs.rightBlindspot)
        else:
          self.assertFalse(last_cs.leftBlindspot)
          self.assertFalse(last_cs.rightBlindspot)

  def test_wmi_expansion_fuzzy_radar_matching_and_car_selected(self):
    expected_wmis = {WMI.AUDI_EUROPE_MPV, WMI.AUDI_GERMANY_CAR, WMI.AUDI_SPORT, WMI.AUDI_HUNGARY, WMI.VOLKSWAGEN_CHINA_FAW}
    self.assertEqual(CAR.AUDI_Q3_MK2.config.wmis, expected_wmis)

    # Unseen 2024/2025 2Q0907572* and 2Q0907567* software revisions match Audi Q3 VINs fuzzily
    for wmi in ("WA1", "WAU", "WUA", "TRU", "LFV"):
      vin = f"{wmi}ZZZF3X00000001"
      for unseen_fw in (b"\xf1\x872Q0907572AM\xf1\x890512", b"\xf1\x872Q0907567E \xf1\x890562"):
        matches = match_fw_to_car_fuzzy({(0x757, None): {unseen_fw}}, vin, FW_VERSIONS)
        self.assertEqual(matches, {str(CAR.AUDI_Q3_MK2)})

      # Non-2Q0 unknown radar FW must still be rejected
      bad_matches = match_fw_to_car_fuzzy({(0x757, None): {b"\xf1\x877H9907572AA\xf1\x890396"}}, vin, FW_VERSIONS)
      self.assertEqual(bad_matches, set())

    with tempfile.TemporaryDirectory() as tmp_params:
      key_dir = Path(tmp_params) / "d"
      key_dir.mkdir(parents=True, exist_ok=True)
      (key_dir / "CarSelected").write_text("AUDI_Q3_MK2\n", encoding="utf-8")

      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
      sample_frames = plant.step_frames(v_kph=0.0, tsk_status=2)
      calls = 0

      def fake_recv(wait_for_one=False):
        nonlocal calls
        calls += 1
        return [sample_frames] if wait_for_one and calls <= 210 else []

      with patch.dict(os.environ, {"PARAMS_ROOT": tmp_params, "SKIP_FW_QUERY": "1"}):
        cand, _, _, _, source, _ = run_fingerprint(fake_recv, lambda msgs: None, lambda obd: None, None)
        self.assertNotEqual(source, structs.CarParams.FingerprintSource.fixed)

        calls = 0
        ci = get_car(fake_recv, lambda msgs: None, lambda obd: None, alpha_long_allowed=True, is_release=True)
        self.assertNotEqual(ci.CP.fingerprintSource, structs.CarParams.FingerprintSource.fixed)

      # A persisted menu selection cannot turn a fuzzy FW match into an exact one.
      cached = structs.CarParams()
      cached.brand = "volkswagen"
      cached.carVin = "WA1ZZZF3X00000001"
      fw_entry = structs.CarParams.CarFw()
      fw_entry.brand = "volkswagen"
      fw_entry.ecu = structs.CarParams.Ecu.fwdRadar
      fw_entry.address = 0x757
      fw_entry.fwVersion = b"\xf1\x872Q0907572AM\xf1\x890512"
      cached.carFw = [fw_entry]

      with patch.dict(os.environ, {"PARAMS_ROOT": tmp_params}, clear=False):
        os.environ.pop("SKIP_FW_QUERY", None)
        calls = 0
        cand_fw, _, _, _, src_fw, exact_fw = run_fingerprint(
          fake_recv, lambda msgs: None, lambda obd: None, cached.as_reader()
        )
        self.assertEqual(cand_fw, "AUDI_Q3_MK2")
        self.assertEqual(src_fw, structs.CarParams.FingerprintSource.fw)
        self.assertFalse(exact_fw)

        calls = 0
        ci_fixed = get_car(
          fake_recv,
          lambda msgs: None,
          lambda obd: None,
          alpha_long_allowed=True,
          is_release=True,
          cached_params=cached.as_reader(),
        )
        self.assertEqual(ci_fixed.CP.fingerprintSource, structs.CarParams.FingerprintSource.fw)
        self.assertTrue(ci_fixed.CP.fuzzyFingerprint)


class TestAudiQ3LargeTurnEpsAntiFault(unittest.TestCase):
  """F16: compute_hca_envelope_scale, sharp-turn 0->130->0 deg ramp/standby/hysteresis, inward dither, and EPS 4/8 recovery."""

  def test_compute_hca_envelope_scale_boundaries_and_monotonicity(self):
    self.assertEqual(compute_hca_envelope_scale(0.0, 0.0, False), (1.0, True))
    self.assertEqual(compute_hca_envelope_scale(HCA_MAX_ABS_ANGLE_FULL_DEG, HCA_MAX_ABS_RATE_FULL_DEG_S, False), (1.0, True))
    self.assertEqual(compute_hca_envelope_scale(-HCA_MAX_ABS_ANGLE_FULL_DEG, -HCA_MAX_ABS_RATE_FULL_DEG_S, False), (1.0, True))

    s_mid_a, ok_mid_a = compute_hca_envelope_scale(95.0, 0.0, False)
    self.assertTrue(ok_mid_a)
    self.assertAlmostEqual(s_mid_a, 0.5, places=6)

    s_mid_r, ok_mid_r = compute_hca_envelope_scale(0.0, 165.0, False)
    self.assertTrue(ok_mid_r)
    self.assertAlmostEqual(s_mid_r, 0.5, places=6)

    self.assertEqual(compute_hca_envelope_scale(HCA_MAX_ABS_ANGLE_STANDBY_DEG, 0.0, False), (0.0, False))
    self.assertEqual(compute_hca_envelope_scale(-120.0, 0.0, False), (0.0, False))
    self.assertEqual(compute_hca_envelope_scale(0.0, HCA_MAX_ABS_RATE_STANDBY_DEG_S, False), (0.0, False))
    self.assertEqual(compute_hca_envelope_scale(float("nan"), 0.0, False), (0.0, False))

    # Driver pressed gently reduces scale below 1.0 even at moderate angles
    s_drv, ok_drv = compute_hca_envelope_scale(50.0, 20.0, True)
    self.assertTrue(ok_drv)
    self.assertAlmostEqual(s_drv, 0.75, places=6)

    # Monotonic non-increasing with |angle|
    prev_scale = 1.0
    for angle in range(130):
      sc, allowed = compute_hca_envelope_scale(float(angle), 20.0, False)
      self.assertLessEqual(sc, prev_scale + 1e-9)
      if angle >= 105:
        self.assertFalse(allowed)
        self.assertEqual(sc, 0.0)
      prev_scale = sc

  def test_sharp_turn_0_to_130_to_0_closed_loop_libsafety_zero_violations(self):
    fp = gen_empty_fingerprint()
    fp[0] = {0x086: 8, 0x09F: 8, 0x0AD: 8, 0x0B2: 8, 0x0FD: 8, 0x106: 8, 0x120: 8, 0x121: 8, 0x12B: 8, 0x3BE: 8}
    fp[2] = {0x122: 8, 0x126: 8, 0x397: 8}
    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)

    for sign in (1, -1):
      with self.subTest(direction="left" if sign > 0 else "right"):
        CI = CarInterface(CP)
        safety = _init_libsafety(CP)
        self.assertFalse(safety.get_controls_allowed())
        plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
        hca_parser = CANParser("vw_mqb", [("HCA_01", float("nan"))], 0)
        now_ns = 0

        CC = structs.CarControl(enabled=True, latActive=True, longActive=False)
        CC.actuators.torque = 1.0 * sign  # Full +-300 request
        CC.actuators.accel = -0.2
        CC.actuators.longControlState = LongCtrlState.pid
        CC_reader = CC.as_reader()

        # Trajectory:
        # Phase 1 (180 steps = 1.8s): 0 deg -> saturates cleanly to +-300 (Status_HCA == 5)
        # Phase 2 (100 steps = 1.0s): 0 -> 130 deg (130 deg/s) + EPS_HCA_Status=4 REJECTED past 95 deg
        #   -> tapers smoothly, ramps down at <=10/frame with Status_HCA=5 until torque==0, then Status_HCA=3!
        # Phase 3 (40 steps = 0.4s): unwinds 130 -> 98 deg (> 95 deg hysteresis) -> stays in Status_HCA=3 standby!
        # Phase 4 (120 steps = 1.2s): unwinds 98 -> 0 deg (<= 95 deg re-entry) -> recovers 3 -> 5 smoothly at +4/frame!
        angles = (
          [0.0] * 180
          + [130.0 * (k + 1) / 100.0 for k in range(100)]
          + [130.0 - 32.0 * (k + 1) / 40.0 for k in range(40)]
          + [max(0.0, 98.0 - 110.0 * (k + 1) / 120.0) for k in range(120)]
        )

        saw_saturated_300 = False
        saw_standby_3 = False
        hysteresis_stayed_standby = True
        saw_recovered_5 = False
        prev_hca_torque = 0

        # Let the CAN inputs settle in standby before the driver engages stock ACC.
        for idx, raw_angle in enumerate(angles):
          angle = sign * raw_angle
          prev_angle = angles[idx - 1] * sign if idx > 0 else 0.0
          rate = float(np.clip((angle - prev_angle) / DT_CTRL, -135.0, 135.0)) if idx > 0 else 0.0
          eps_status = 4 if abs(angle) > 96.0 else 5

          safety.set_timer(idx * 10_000)
          rx = plant.step_frames(
            v_kph=35.0,
            tsk_status=2 if idx < 14 else 3,
            steer_angle_deg=angle,
            steer_rate_deg=rate,
            hca_status=eps_status,
          )
          for msg in rx:
            self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)

          CS = CI.update([(now_ns, rx)])
          # Zero temporary/permanent steer faults throughout the entire 130 deg turn!
          if idx > 10:
            self.assertFalse(CS.steerFaultTemporary, f"Unexpected steerFaultTemporary at step={idx}, angle={angle}")
            self.assertFalse(CS.steerFaultPermanent, f"Unexpected steerFaultPermanent at step={idx}, angle={angle}")

          _, sends = CI.apply(CC_reader, now_ns)
          for msg in sends:
            addr, dat, src = msg
            self.assertEqual(
              safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)),
              1,
              f"Panda TX violation at step={idx}, angle={angle}, msg={hex(addr)}",
            )
            if addr == 0x126:
              hca_parser.update([(now_ns, [msg])])
              mag = int(hca_parser.vl["HCA_01"]["HCA_01_LM_Offset"])
              off_sign = int(hca_parser.vl["HCA_01"]["HCA_01_LM_OffSign"])
              signed_tq = -mag if off_sign else mag
              status_hca = int(hca_parser.vl["HCA_01"]["HCA_01_Status_HCA"])
              sendestatus = int(hca_parser.vl["HCA_01"]["HCA_01_Sendestatus"])

              # Verify rate limit & Status_HCA / Sendestatus invariant on every 50Hz HCA_01 frame
              self.assertLessEqual(abs(signed_tq - prev_hca_torque), 10)
              if signed_tq == 0:
                self.assertEqual((status_hca, sendestatus), (3, 0))
              else:
                self.assertEqual((status_hca, sendestatus), (5, 1))
              prev_hca_torque = signed_tq

              if idx < 180 and abs(signed_tq) == 300:
                saw_saturated_300 = True
              if 280 <= idx < 320 and raw_angle > HCA_HYSTERESIS_REENTRY_ANGLE_DEG:
                if status_hca == 3 and signed_tq == 0:
                  saw_standby_3 = True
                elif saw_standby_3:
                  hysteresis_stayed_standby = False
              if idx >= 360 and status_hca == 5 and abs(signed_tq) >= 40:
                saw_recovered_5 = True

          now_ns += int(DT_CTRL * 1e9)

        self.assertTrue(saw_saturated_300)
        self.assertTrue(saw_standby_3)
        self.assertTrue(hysteresis_stayed_standby)
        self.assertTrue(saw_recovered_5)

  def test_inward_saturation_dither_over_8_seconds_with_libsafety(self):
    fp = gen_empty_fingerprint()
    fp[0] = {0x086: 8, 0x09F: 8, 0x0AD: 8, 0x0B2: 8, 0x0FD: 8, 0x106: 8, 0x120: 8, 0x121: 8, 0x12B: 8, 0x3BE: 8}
    fp[2] = {0x122: 8, 0x126: 8, 0x397: 8}
    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)

    for sign, expected_sat, expected_dither in ((1, 300, 299), (-1, -300, -299)):
      CI = CarInterface(CP)
      safety = _init_libsafety(CP)
      self.assertFalse(safety.get_controls_allowed())
      plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
      hca_parser = CANParser("vw_mqb", [("HCA_01", float("nan"))], 0)
      now_ns = 0

      CC = structs.CarControl(enabled=True, latActive=True, longActive=False)
      CC.actuators.torque = 1.0 * sign
      CC_reader = CC.as_reader()

      torques: list[int] = []
      # Let the CAN inputs settle in standby before the driver engages stock ACC.
      for idx in range(800):  # 8.0s at 100Hz = 400 HCA_01 frames at 50Hz (> 6.0s EPS limit)
        safety.set_timer(idx * 10_000)
        rx = plant.step_frames(v_kph=60.0, tsk_status=2 if idx < 14 else 3, steer_angle_deg=25.0 * sign)
        for msg in rx:
          self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
        CI.update([(now_ns, rx)])
        _, sends = CI.apply(CC_reader, now_ns)
        for msg in sends:
          addr, dat, src = msg
          self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
          if addr == 0x126:
            hca_parser.update([(now_ns, [msg])])
            mag = int(hca_parser.vl["HCA_01"]["HCA_01_LM_Offset"])
            signed_tq = -mag if int(hca_parser.vl["HCA_01"]["HCA_01_LM_OffSign"]) else mag
            torques.append(signed_tq)
        now_ns += int(DT_CTRL * 1e9)

      # Verify saturated +-300 dithers inward to +-299 multiple times over 8s and never stays constant > 96 frames
      self.assertGreaterEqual(torques.count(expected_sat), 250)
      self.assertGreaterEqual(torques.count(expected_dither), 3)
      run_len = 0
      max_const_sat_frames = 0
      for tq in torques:
        if tq == expected_sat:
          run_len += 1
          max_const_sat_frames = max(max_const_sat_frames, run_len)
        else:
          run_len = 0
      self.assertLessEqual(max_const_sat_frames, 96)

  def test_carstate_hca_status_transient_suppression_vs_genuine_faults(self):
    CP = CarInterface.get_non_essential_params(CAR.AUDI_Q3_MK2)
    cs = CarInterface.CarState(CP)

    # Complete EPS init with READY
    self.assertEqual(cs.update_hca_state("READY", in_drive=True), (False, False))

    # High-angle (>85 deg), high-rate (>140 deg/s), or driver-pressed REJECTED/PREEMPTED -> (False, False)
    self.assertEqual(cs.update_hca_state("REJECTED", in_drive=True, steering_angle_deg=110.0), (False, False))
    self.assertEqual(cs.update_hca_state("PREEMPTED", in_drive=True, steering_angle_deg=20.0, steering_pressed=True), (False, False))
    # Grace window immediately after unwinding below 85 deg while EPS is still transitioning 4 -> 3/5
    self.assertEqual(cs.update_hca_state("REJECTED", in_drive=True, steering_angle_deg=70.0), (False, False))

    # Expire recovery window in normal straight hands-off driving -> unexpected REJECTED sets temp_fault=True, perm_fault=False
    for _ in range(55):
      cs.update_hca_state("ACTIVE", in_drive=True, steering_angle_deg=5.0)
    self.assertEqual(cs.update_hca_state("REJECTED", in_drive=True, steering_angle_deg=5.0), (True, False))
    self.assertEqual(cs.update_hca_state("ACTIVE", in_drive=True, steering_angle_deg=5.0), (False, False))

    # Genuine permanent faults (DISABLED or post-init FAULT) MUST report perm_fault=True
    self.assertEqual(cs.update_hca_state("DISABLED", in_drive=True), (False, True))
    self.assertEqual(cs.update_hca_state("FAULT", in_drive=True, steering_angle_deg=115.0), (False, True))

  def test_nonfinite_inputs_and_immediate_steering_disengagement(self):
    # Item 8: Non-finite (NaN / +-Inf) guards in compute_hca_envelope_scale and CarController.update
    for bad_val in (float("nan"), float("inf"), float("-inf")):
      self.assertEqual(compute_hca_envelope_scale(bad_val, 0.0, False), (0.0, False))
      self.assertEqual(compute_hca_envelope_scale(0.0, bad_val, False), (0.0, False))

    fp = gen_empty_fingerprint()
    fp[0] = {0x086: 8, 0x09F: 8, 0x0AD: 8, 0x0B2: 8, 0x0FD: 8, 0x106: 8, 0x120: 8, 0x121: 8, 0x12B: 8, 0x3BE: 8}
    fp[2] = {0x122: 8, 0x126: 8, 0x397: 8}
    CP = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)
    CI = CarInterface(CP)
    safety = _init_libsafety(CP)
    safety.set_controls_allowed(True)
    plant = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
    hca_parser = CANParser("vw_mqb", [("HCA_01", float("nan"))], 0)
    now_ns = 10_000_000
    step_cnt = 0

    def step_frame(cc_msg, *, angle=10.0, drv_tq=0.0):
      nonlocal now_ns, step_cnt
      safety.set_timer(step_cnt * 10_000)
      step_cnt += 1
      rx = plant.step_frames(v_kph=50.0, tsk_status=3, steer_angle_deg=angle, driver_torque=drv_tq)
      for msg in rx:
        self.assertEqual(safety.safety_rx_hook(libsafety_py.make_CANPacket(msg.address, msg.src, msg.dat)), 1)
      CI.update([(now_ns, rx)])
      act_out, sends = CI.apply(cc_msg.as_reader(), now_ns)
      self.assertTrue(math.isfinite(act_out.torque))
      self.assertTrue(math.isfinite(act_out.accel))
      for addr, dat, src in sends:
        self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)), 1)
      now_ns += int(DT_CTRL * 1e9)
      return sends

    # 1. Ramp up to saturated +300
    cc_on = structs.CarControl(enabled=True, latActive=True, longActive=True)
    cc_on.actuators.torque = 1.0
    cc_on.actuators.accel = 0.5
    cc_on.actuators.longControlState = LongCtrlState.pid
    cc_on.hudControl.setSpeed = 20.0
    for _ in range(160):
      step_frame(cc_on, angle=15.0)
    self.assertEqual(CI.CC.apply_torque_last, 300)

    # 2. Inject NaN / Inf in actuators.torque, actuators.accel, and hudControl.setSpeed -> zero crash, zero CFFI fault
    for non_finite in (float("nan"), float("inf"), float("-inf")):
      cc_bad = structs.CarControl(enabled=True, latActive=True, longActive=True)
      cc_bad.actuators.torque = non_finite
      cc_bad.actuators.accel = non_finite
      cc_bad.actuators.longControlState = LongCtrlState.pid
      cc_bad.hudControl.setSpeed = non_finite
      step_frame(cc_bad, angle=15.0)

    # Revoking lateral control must clear torque on the very next steering transmission.
    for _ in range(30):
      step_frame(cc_on)
    self.assertEqual(CI.CC.apply_torque_last, 300)
    cc_lat_off = structs.CarControl(enabled=True, latActive=False)
    cc_lat_off.actuators.torque = 1.0
    steering_frames = 0
    for _ in range(70):
      for msg in step_frame(cc_lat_off):
        if msg[0] == 0x126:
          hca_parser.update([(now_ns, [msg])])
          values = hca_parser.vl["HCA_01"]
          self.assertEqual(values["HCA_01_LM_Offset"], 0)
          self.assertEqual(values["HCA_01_Sendestatus"], 0)
          self.assertEqual(values["HCA_01_Status_HCA"], 3)
          steering_frames += 1
    self.assertEqual(steering_frames, 35)

    # 4. Rapid driver sign flips & actuator sign flips -> 0 CFFI libsafety violations
    for idx in range(120):
      cc_flip = structs.CarControl(enabled=True, latActive=True, longActive=True)
      cc_flip.actuators.torque = 1.0 if (idx // 15) % 2 == 0 else -1.0
      cc_flip.actuators.accel = -0.5
      cc_flip.actuators.longControlState = LongCtrlState.pid
      drv = -220.0 if (idx // 10) % 2 == 0 else 220.0
      step_frame(cc_flip, angle=30.0, drv_tq=drv)

    # The retired setting cannot keep torque active when cruise is engaged.
    with patch.dict(os.environ, {"AUDI_Q3_ALWAYS_ON_LATERAL": "0"}):
      cp_no_alka = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp, [], alpha_long=True, is_release=True, docs=False)
    ci_no_alka = CarInterface(cp_no_alka)
    s_no_alka = _init_libsafety(cp_no_alka)
    s_no_alka.set_controls_allowed(True)
    plant_no_alka = MQBCanPlant(pt_bus=0, cam_bus=2, radar_bus=2)
    t_ns = 10_000_000
    for k in range(160):
      s_no_alka.set_timer(k * 10_000)
      rx_na = plant_no_alka.step_frames(v_kph=60.0, tsk_status=3, steer_angle_deg=10.0)
      for m in rx_na:
        self.assertEqual(s_no_alka.safety_rx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat)), 1)
      ci_no_alka.update([(t_ns, rx_na)])
      cc_na = structs.CarControl(enabled=True, latActive=True, longActive=True)
      cc_na.actuators.torque = 1.0
      cc_na.actuators.longControlState = LongCtrlState.pid
      _, sends_na = ci_no_alka.apply(cc_na.as_reader(), t_ns)
      for a, d, b in sends_na:
        self.assertEqual(s_no_alka.safety_tx_hook(libsafety_py.make_CANPacket(a, b, d)), 1)
      t_ns += int(DT_CTRL * 1e9)
    self.assertEqual(ci_no_alka.CC.apply_torque_last, 300)

    for k in range(70):
      s_no_alka.set_timer((160 + k) * 10_000)
      rx_na = plant_no_alka.step_frames(v_kph=60.0, tsk_status=3, steer_angle_deg=10.0)
      for m in rx_na:
        self.assertEqual(s_no_alka.safety_rx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat)), 1)
      ci_no_alka.update([(t_ns, rx_na)])
      cc_na_off = structs.CarControl(enabled=True, latActive=False, longActive=True)
      cc_na_off.actuators.longControlState = LongCtrlState.pid
      _, sends_na = ci_no_alka.apply(cc_na_off.as_reader(), t_ns)
      for a, d, b in sends_na:
        self.assertEqual(s_no_alka.safety_tx_hook(libsafety_py.make_CANPacket(a, b, d)), 1)
      self.assertEqual(ci_no_alka.CC.apply_torque_last, 0)
      t_ns += int(DT_CTRL * 1e9)
    self.assertEqual(ci_no_alka.CC.apply_torque_last, 0)

  def test_cross_verify_auto_mode_persisted_t2_and_pt_collision_guard(self) -> None:
    import json
    import tempfile
    from pathlib import Path

    # Pre-relay fingerprint where closed relay leaks 0x122 onto Bus 0 as well as Bus 2
    fp_leaked = {
      0: {addr: 8 for addr in (0x086, 0x09F, 0x0AD, 0x0B2, 0x0FD, 0x106, 0x117, 0x120, 0x121, 0x122, 0x12B, 0x30B, 0x3BE)},
      1: {},
      2: {addr: 8 for addr in (0x117, 0x122, 0x126, 0x12E, 0x30C, 0x30F, 0x397)},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      params_d = Path(tmpdir) / "d"
      params_d.mkdir(parents=True, exist_ok=True)
      with patch.dict(os.environ, {"PARAMS_ROOT": tmpdir, "OPENPILOT_PREFIX": "d", "AUDI_Q3_HARNESS_MODE": "0"}):
        # First ignition (no persisted topology yet): safely defaults to Tier 3 Stock ACC
        cp_first = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_leaked, [], alpha_long=True, is_release=True, docs=False)
        self.assertFalse(cp_first.openpilotLongitudinalControl)

        # A previous wiring observation cannot grant control on this drive.
        (params_d / "AudiQ3DetectedTopology").write_text(
          json.dumps({"topology_id": "T2", "longitudinal_tier": 1, "uds_radar_silenced": False}),
          encoding="utf-8",
        )
        cp_next = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_leaked, [], alpha_long=True, is_release=True, docs=False)
        self.assertFalse(cp_next.openpilotLongitudinalControl)
        self.assertFalse(cp_next.flags & VolkswagenFlags.RADAR_ISOLATED)

    # Use an independently observed isolated radar for a bench-only wiring-change check.
    fp_isolated = {b: dict(values) for b, values in fp_leaked.items()}
    del fp_isolated[0][0x122]
    cp = CarInterface.get_params(CAR.AUDI_Q3_MK2, fp_isolated, [], True, False, False)
    self.assertTrue(cp.openpilotLongitudinalControl)
    ci = CarInterface(cp)
    plant = MQBCanPlant(radar_bus=2)
    cc = structs.CarControl(enabled=True, longActive=True)
    cc.actuators.accel = 1.0
    for tick in range(35):
      ts = (tick + 1) * 10_000_000
      rx = plant.step_frames(tsk_status=3)
      if tick == 20:
        radar = next(m for m in rx if m.address == 0x122)
        # A transmit echo has a different source ID and must not masquerade as a physical sender.
        ci.update([(ts - 1, [CanData(radar.address, radar.dat, 128)])])
        self.assertFalse(ci.CS.uds_radar_reawakened)
        rx.append(CanData(radar.address, radar.dat, 0))
      cs = ci.update([(ts, rx)])
      _, sends = ci.apply(cc.as_reader(), ts)
      if tick >= 20:
        self.assertTrue(cs.accFaulted)
        self.assertFalse(any(addr in (0x122, 0x12e, 0x30c) for addr, _, _ in sends))
      else:
        self.assertFalse(ci.CS.uds_radar_reawakened)


if __name__ == "__main__":
  unittest.main()
