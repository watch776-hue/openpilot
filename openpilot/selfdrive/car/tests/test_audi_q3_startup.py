import json
import logging
import unittest
from unittest.mock import Mock, patch

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import get_car
from opendbc.car.structs import CarParams
from opendbc.car.volkswagen.interface import apply_q3_j533_firmware_limits
from opendbc.car.volkswagen.values import CAR
from openpilot.selfdrive.car.audi_q3_diagnostics import StartupDiagnostics
from openpilot.selfdrive.ui.layouts.settings.audi_q3_report import format_startup_report
from openpilot.system.ui.lib.multilang import tr


class TestStartupReport(unittest.TestCase):
  def setUp(self):
    self.params = Mock()
    self.startup = StartupDiagnostics(self.params, logging.getLogger(__name__))

  def identify(self, model, radar_buses, can1_ids=()):
    buses = gen_empty_fingerprint()
    buses[0] = {0x09F: 8, 0x0FD: 8, 0x120: 8, 0x12B: 8}
    buses[1] = dict.fromkeys(can1_ids, 8)
    buses[2] = {0x126: 8, 0x30F: 8}
    for bus in radar_buses:
      buses[bus][0x122] = 8
    with patch("opendbc.car.car_helpers.fingerprint", return_value=(model, buses, "PRIVATE-TEST-VIN", [], CarParams.FingerprintSource.can, True)):
      ci = get_car(None, None, None, False, False, on_fingerprint=self.startup.observe_fingerprint)
    self.startup.interface_selected(ci.CP)
    limited = apply_q3_j533_firmware_limits(ci.CP)
    self.startup.finish(ci.CP, limited, True, ci.CC is not None)
    report = self.params.put.call_args.args[1]
    self.assertNotIn("PRIVATE-TEST-VIN", json.dumps(report))
    return report

  def test_startup_stages_replace_previous_record(self):
    for phase in ("waiting_can", "identifying"):
      self.startup.save(phase)
      key, report = self.params.put.call_args.args
      self.assertEqual(key, StartupDiagnostics.KEY)
      self.assertNotIn("passive", report)
      self.assertEqual(report["phase"], phase)
      self.assertIn("started", report)
      self.assertNotEqual(format_startup_report(report)["badge_text"], "Dashcam Mode")

  def test_shared_radar_is_read_only(self):
    report = self.identify(CAR.AUDI_Q3_MK2, [0, 2])
    self.assertTrue(report["firmware_limited"])
    self.assertTrue(report["master"])
    self.assertEqual(report["radar"], [0, 2])
    self.assertEqual(report["safety"], ["noOutput"])
    display = format_startup_report(report)
    self.assertEqual(display["badge_text"], "Dashcam Mode")
    self.assertIn("CAN 0, CAN 2", display["summary_text"])
    self.assertIn("0x30F", display["summary_text"])

  def test_supported_radar_on_can_two(self):
    report = self.identify(CAR.AUDI_Q3_MK2, [2])
    self.assertFalse(report["firmware_limited"])
    self.assertEqual(report["routing_flags"], ["RADAR_ISOLATED"])
    self.assertEqual(report["safety"], ["volkswagen"])
    self.assertNotEqual(format_startup_report(report)["badge_text"], "Dashcam Mode")

  def test_can_one_is_reported(self):
    report = self.identify(CAR.AUDI_Q3_MK2, [1])
    self.assertTrue(report["firmware_limited"])
    self.assertEqual(report["radar"], [1])
    self.assertEqual(report["bsm"], [2])
    self.assertEqual(report["bus_ids"], {"0": 4, "1": 1, "2": 2})
    self.assertIn("RADAR_BUS1", report["routing_flags"])

  def test_transmit_echoes_are_not_counted(self):
    self.startup.observe_fingerprint({0: {0x120: 8}, 130: {0x122: 8, 0x30F: 8}})
    self.assertEqual(self.startup.report["bus_ids"], {"0": 1})
    self.assertEqual(self.startup.report["radar"], [])
    self.assertEqual(self.startup.report["bsm"], [])
    self.startup.observe_fingerprint({2: {0xB2: 8}, 129: {0x40: 8}})
    self.assertEqual(self.startup.report["can1_gateway_ids"], [])

  def test_gateway_evidence_does_not_infer_from_bus_count_or_other_buses(self):
    report = self.identify(CAR.AUDI_Q3_MK2, [0, 2])
    gateway_label = tr("MQB gateway IDs on CAN 1")
    legacy = {k: v for k, v in report.items() if k != "can1_gateway_ids"}
    self.assertIn(f"{gateway_label}  {tr('No sample')}", format_startup_report(legacy)["summary_text"])
    for ids, expected in (((0x122,), []), ((0x86, 0x40, 0xFD, 0xB2), ["0x40", "0x86", "0xB2", "0xFD"]), ((0xB2,), ["0xB2"])):
      with self.subTest(ids=ids):
        report = self.identify(CAR.AUDI_Q3_MK2, [0, 2], can1_ids=ids)
        self.assertEqual(report["can1_gateway_ids"], expected)
        display = format_startup_report(report)
        self.assertIn(f"{gateway_label}  {', '.join(expected) or tr('Not seen')}", display["summary_text"])
        self.assertEqual(display["badge_text"], "Dashcam Mode")

  def test_unrecognized_and_missing_observation(self):
    report = self.identify(None, [])
    self.assertTrue(report["unknown"])
    self.assertTrue(report["interface_dashcam"])
    self.assertFalse(report["firmware_limited"])
    self.assertEqual(report["radar"], [])
    self.assertNotEqual(format_startup_report(report)["summary_text"], format_startup_report({**report, "radar": None})["summary_text"])

  def test_disabled_switch_and_unavailable_key(self):
    report = self.identify(CAR.AUDI_Q3_MK2, [2])
    for update in ({"master": False, "passive": True}, {"missing_key": True}, {"controller": False, "passive": True}):
      with self.subTest(update=update):
        display = format_startup_report({**report, **update})
        self.assertEqual(display["badge_text"], "Dashcam Mode")
        self.assertNotEqual(display["summary_text"], format_startup_report(report)["summary_text"])

  def test_empty_or_invalid_records(self):
    for raw in (None, {}, [], {"phase": []}, {"phase": "complete", "started": []}):
      self.assertNotEqual(format_startup_report(raw)["badge_text"], "Dashcam Mode")
