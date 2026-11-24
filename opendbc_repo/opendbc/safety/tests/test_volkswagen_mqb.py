#!/usr/bin/env python3
import os
from pathlib import Path
import unittest
import numpy as np
from opendbc.car.structs import CarParams
import opendbc.safety.tests.common as common
from opendbc.safety.tests.libsafety import libsafety_py

MAX_ACCEL = 2.0
MIN_ACCEL = -3.5

FLAG_VOLKSWAGEN_LONG_CONTROL = 1
FLAG_VOLKSWAGEN_ALWAYS_ON_LATERAL = 2
FLAG_VOLKSWAGEN_RADAR_BUS1 = 4
FLAG_VOLKSWAGEN_AEB_SPOOF = 8
FLAG_VOLKSWAGEN_BUS_SWAP = 16

MSG_LH_EPS_03 = 0x9F       # RX from EPS, for driver steering torque; TX on cam_bus
MSG_ESP_19 = 0xB2          # RX from ABS, for wheel speeds
MSG_ESP_05 = 0x106         # RX from ABS, for brake pressure
MSG_ACC_10 = 0x117         # Forwarded from radar or TX by OP (AEB spoof), FCW/AEB control
MSG_TSK_06 = 0x120         # RX from ECU, for ACC status from drivetrain coordinator
MSG_MOTOR_20 = 0x121       # RX from ECU, for driver throttle input
MSG_ACC_06 = 0x122         # TX by OP, ACC control instructions to the drivetrain coordinator
MSG_HCA_01 = 0x126         # TX by OP, Heading Control Assist steering torque
MSG_GRA_ACC_01 = 0x12B     # TX by OP, ACC control buttons for cancel/resume/speed
MSG_ACC_07 = 0x12E         # TX by OP, ACC control instructions to the drivetrain coordinator
MSG_ACC_15 = 0x2A9         # Forwarded from radar or TX by OP (AEB spoof), FCW/AEB HUD
MSG_ACC_02 = 0x30C         # TX by OP, ACC HUD data to the instrument cluster
MSG_LDW_02 = 0x397         # TX by OP, Lane line recognition and text alerts
MSG_MOTOR_14 = 0x3BE       # RX from ECU, for brake switch status
MSG_FWD_RADAR_UDS = 0x757  # TX by OP, Tier 2 UDS TesterPresent keepalive to J428 radar

UDS_TESTER_PRESENT = b"\x02\x3E\x80\x00\x00\x00\x00\x00"


class TestVolkswagenMqbSafetyBase(common.CarSafetyTest, common.DriverTorqueSteeringSafetyTest):
  DBC = "vw_mqb"
  SAFETY_MODEL = CarParams.SafetyModel.volkswagen

  PT_BUS = 0
  CAM_BUS = 2

  RELAY_MALFUNCTION_ADDRS = {0: (MSG_HCA_01, MSG_LDW_02), 2: (MSG_LH_EPS_03,)}

  MAX_RATE_UP = 4
  MAX_RATE_DOWN = 10
  MAX_TORQUE_LOOKUP = [0], [300]
  MAX_RT_DELTA = 75

  DRIVER_TORQUE_ALLOWANCE = 80
  DRIVER_TORQUE_FACTOR = 3

  # Wheel speeds _esp_19_msg
  def _speed_msg(self, speed, bus=None):
    values = {"ESP_%s_Radgeschw_02" % s: speed for s in ["HL", "HR", "VL", "VR"]}
    return self.packer.make_can_msg_safety("ESP_19", self.PT_BUS if bus is None else bus, values)

  # Driver brake pressure over threshold
  def _esp_05_msg(self, brake, bus=None):
    values = {"ESP_Fahrer_bremst": brake}
    return self.packer.make_can_msg_safety("ESP_05", self.PT_BUS if bus is None else bus, values)

  # Brake pedal switch
  def _motor_14_msg(self, brake, bus=None):
    values = {"MO_Fahrer_bremst": brake}
    return self.packer.make_can_msg_safety("Motor_14", self.PT_BUS if bus is None else bus, values)

  def _user_brake_msg(self, brake):
    return self._motor_14_msg(brake)

  # Driver throttle input
  def _user_gas_msg(self, gas, bus=None):
    values = {"MO_Fahrpedalrohwert_01": gas}
    return self.packer.make_can_msg_safety("Motor_20", self.PT_BUS if bus is None else bus, values)

  # ACC engagement status
  def _tsk_status_msg(self, enable, main_switch=True, status=None, bus=None):
    if status is not None:
      tsk_status = status
    elif main_switch:
      tsk_status = 3 if enable else 2
    else:
      tsk_status = 0
    values = {"TSK_Status": tsk_status}
    return self.packer.make_can_msg_safety("TSK_06", self.PT_BUS if bus is None else bus, values)

  def _pcm_status_msg(self, enable):
    return self._tsk_status_msg(enable)

  # Driver steering input torque
  def _torque_driver_msg(self, torque, bus=None):
    values = {"EPS_Lenkmoment": abs(torque), "EPS_VZ_Lenkmoment": torque < 0}
    return self.packer.make_can_msg_safety("LH_EPS_03", self.PT_BUS if bus is None else bus, values)

  # openpilot steering output torque
  def _torque_cmd_msg(self, torque, steer_req=1, bus=None):
    values = {"HCA_01_LM_Offset": abs(torque), "HCA_01_LM_OffSign": torque < 0, "HCA_01_Sendestatus": steer_req}
    return self.packer.make_can_msg_safety("HCA_01", self.PT_BUS if bus is None else bus, values)

  # Cruise control buttons
  def _gra_acc_01_msg(self, cancel=0, resume=0, _set=0, tip_hoch=0, tip_runter=0, tip_stufe_2=0, bus=None):
    values = {
      "GRA_Abbrechen": cancel,
      "GRA_Tip_Setzen": _set,
      "GRA_Tip_Wiederaufnahme": resume,
      "GRA_Tip_Hoch": tip_hoch,
      "GRA_Tip_Runter": tip_runter,
      "GRA_Tip_Stufe_2": tip_stufe_2,
    }
    return self.packer.make_can_msg_safety("GRA_ACC_01", self.CAM_BUS if bus is None else bus, values)

  # Acceleration request to drivetrain coordinator
  def _acc_06_msg(self, accel, bus=None):
    values = {"ACC_Sollbeschleunigung_02": accel}
    return self.packer.make_can_msg_safety("ACC_06", self.PT_BUS if bus is None else bus, values)

  # Acceleration request to drivetrain coordinator
  def _acc_07_msg(self, accel, secondary_accel=3.02, bus=None):
    values = {"ACC_Sollbeschleunigung_02": accel, "ACC_Folgebeschl": secondary_accel}
    return self.packer.make_can_msg_safety("ACC_07", self.PT_BUS if bus is None else bus, values)

  def _acc_10_msg(self, bus=None):
    return self.packer.make_can_msg_safety("ACC_10", self.PT_BUS if bus is None else bus, {})

  def _acc_15_msg(self, bus=None):
    return common.make_msg(self.PT_BUS if bus is None else bus, MSG_ACC_15, 8)

  def test_cancel_button(self):
    # Disable on rising edge of cancel button
    self._rx(self._tsk_status_msg(False, main_switch=True))
    self.safety.set_controls_allowed(1)
    self._rx(self._gra_acc_01_msg(cancel=True, bus=self.PT_BUS))
    self.assertFalse(self.safety.get_controls_allowed(), "controls allowed after cancel")

  def test_spam_cancel_safety_check(self):
    for tx_bus in (0, 2):
      self.safety.set_controls_allowed(0)
      self.assertTrue(self._tx(self._gra_acc_01_msg(cancel=1, bus=tx_bus)))
      self.assertTrue(self._tx(self._gra_acc_01_msg(tip_hoch=1, bus=tx_bus)))
      self.assertTrue(self._tx(self._gra_acc_01_msg(tip_runter=1, tip_stufe_2=1, bus=tx_bus)))
      self.assertFalse(self._tx(self._gra_acc_01_msg(resume=1, bus=tx_bus)))
      self.assertFalse(self._tx(self._gra_acc_01_msg(_set=1, bus=tx_bus)))
      # do not block resume or set if we are engaged already
      self.safety.set_controls_allowed(1)
      self.assertTrue(self._tx(self._gra_acc_01_msg(resume=1, bus=tx_bus)))
      self.assertTrue(self._tx(self._gra_acc_01_msg(_set=1, bus=tx_bus)))

  # Verify brake_pressed is true if either the switch or pressure threshold signals are true
  def test_redundant_brake_signals(self):
    test_combinations = [(True, True, True), (True, True, False), (True, False, True), (False, False, False)]
    for brake_pressed, motor_14_signal, esp_05_signal in test_combinations:
      self._rx(self._motor_14_msg(False))
      self._rx(self._esp_05_msg(False))
      self.assertFalse(self.safety.get_brake_pressed_prev())
      self._rx(self._motor_14_msg(motor_14_signal))
      self._rx(self._esp_05_msg(esp_05_signal))
      self.assertEqual(brake_pressed, self.safety.get_brake_pressed_prev(),
                       f"expected {brake_pressed=} with {motor_14_signal=} and {esp_05_signal=}")

  def test_fwd_invalid_bus(self):
    self.assertEqual(-1, self.safety.safety_fwd_hook(3, MSG_ACC_10))
    self.assertEqual(-1, self.safety.safety_fwd_hook(-1, MSG_ACC_10))

  def test_rx_wrong_bus_ignored(self):
    # Messages arriving on CAM_BUS instead of PT_BUS must not update safety state
    self._rx(self._speed_msg(0))
    self._rx(self._speed_msg(20, bus=self.CAM_BUS))
    self.assertFalse(self.safety.get_vehicle_moving())
    self._rx(self._user_gas_msg(0))
    self._rx(self._user_gas_msg(10, bus=self.CAM_BUS))
    self.assertFalse(self.safety.get_gas_pressed_prev())
    self._rx(self._motor_14_msg(False))
    self._rx(self._esp_05_msg(False))
    self._rx(self._motor_14_msg(True, bus=self.CAM_BUS))
    self._rx(self._esp_05_msg(True, bus=self.CAM_BUS))
    self.assertFalse(self.safety.get_brake_pressed_prev())


class VolkswagenMqbStockMixin:
  def test_cruise_states(self):
    for state in range(8):
      self._rx(self._tsk_status_msg(False))
      self._rx(self._tsk_status_msg(False, status=state))
      self.assertEqual(state in (3, 4, 5), self.safety.get_controls_allowed())
      self.assertEqual(state in (2, 3, 4, 5), self.safety.safety_a.state.acc_main_on)


class VolkswagenMqbLongMixin:
  INACTIVE_ACCEL = 3.01

  # stock cruise controls are entirely bypassed under openpilot longitudinal control
  def test_disable_control_allowed_from_cruise(self):
    pass

  def test_enable_control_allowed_from_cruise(self):
    pass

  def test_cruise_engaged_prev(self):
    pass

  def test_set_and_resume_buttons(self):
    for button in ["set", "resume"]:
      # ACC main switch must be on, engage on falling edge
      self.safety.set_controls_allowed(0)
      self._rx(self._tsk_status_msg(False, main_switch=False))
      self._rx(self._gra_acc_01_msg(_set=(button == "set"), resume=(button == "resume"), bus=self.PT_BUS))
      self.assertFalse(self.safety.get_controls_allowed(), f"controls allowed on {button} with main switch off")
      self._rx(self._tsk_status_msg(False, main_switch=True))
      self._rx(self._gra_acc_01_msg(_set=(button == "set"), resume=(button == "resume"), bus=self.PT_BUS))
      self.assertFalse(self.safety.get_controls_allowed(), f"controls allowed on {button} rising edge")
      self._rx(self._gra_acc_01_msg(bus=self.PT_BUS))
      self.assertTrue(self.safety.get_controls_allowed(), f"controls not allowed on {button} falling edge")

  def test_main_switch(self):
    # Disable as soon as main switch turns off
    self._rx(self._tsk_status_msg(False, main_switch=True))
    self.safety.set_controls_allowed(1)
    self._rx(self._tsk_status_msg(False, main_switch=False))
    self.assertFalse(self.safety.get_controls_allowed(), "controls allowed after ACC main switch off")

  def test_accel_safety_check(self):
    for controls_allowed in [True, False]:
      # enforce we don't skip over 0 or inactive accel
      for accel in np.concatenate((np.arange(MIN_ACCEL - 2, MAX_ACCEL + 2, 0.03), [0, self.INACTIVE_ACCEL])):
        accel = round(accel, 2)  # floats might not hit exact boundary conditions without rounding
        is_inactive_accel = accel == self.INACTIVE_ACCEL
        send = (controls_allowed and MIN_ACCEL <= accel <= MAX_ACCEL) or is_inactive_accel
        self.safety.set_controls_allowed(controls_allowed)
        # primary accel request used by ECU
        self.assertEqual(send, self._tx(self._acc_06_msg(accel)), (controls_allowed, accel))
        # additional accel request used by ABS/ESP
        self.assertEqual(send, self._tx(self._acc_07_msg(accel)), (controls_allowed, accel))
        # ensure the optional secondary accel field remains inactive for now
        self.assertEqual(is_inactive_accel, self._tx(self._acc_07_msg(accel, secondary_accel=accel)), (controls_allowed, accel))


class VolkswagenMqbAlkaMixin:
  def test_always_on_lateral_state_matrix(self):
    # Test all 8 TSK_Status values x vehicle_moving when controls_allowed is False
    for status in range(8):
      for moving in (False, True):
        self._reset_safety_hooks()
        self._rx(self._tsk_status_msg(False, status=status))
        self.safety.set_controls_allowed(0)
        self._rx(self._speed_msg(20 if moving else 0))
        self.assertFalse(self.safety.get_controls_allowed())
        alka_active = (status in (2, 3, 4, 5)) and moving

        # Zero torque with steer_req=0 is always allowed
        self.assertTrue(self._tx(self._torque_cmd_msg(0, steer_req=0)))
        # Non-zero torque allowed iff ALKA conditions (acc_main_on && vehicle_moving) hold
        self._set_prev_torque(0)
        self.assertEqual(alka_active, self._tx(self._torque_cmd_msg(self.MAX_RATE_UP, steer_req=1)), (status, moving))

        if alka_active:
          # Rate limits (+4 up / -10 down) and +-300 Nm*100 cap still strictly enforced under ALKA
          self._set_prev_torque(300)
          self.assertTrue(self._tx(self._torque_cmd_msg(300, steer_req=1)))
          self._set_prev_torque(300)
          self.assertFalse(self._tx(self._torque_cmd_msg(301, steer_req=1)))
          self._set_prev_torque(-300)
          self.assertTrue(self._tx(self._torque_cmd_msg(-300, steer_req=1)))
          self._set_prev_torque(-300)
          self.assertFalse(self._tx(self._torque_cmd_msg(-301, steer_req=1)))
          self._set_prev_torque(100)
          self.assertFalse(self._tx(self._torque_cmd_msg(100 + self.MAX_RATE_UP + 1, steer_req=1)))

    # Brake press and Cancel button while moving drop controls_allowed (blocking long accel & GRA Set/Resume)
    # while keeping HCA_01 ALKA lateral torque active
    self._reset_safety_hooks()
    self._rx(self._tsk_status_msg(True, status=3))
    self._rx(self._speed_msg(30))
    self.safety.set_controls_allowed(1)
    self._set_prev_torque(100)
    self.assertTrue(self._tx(self._torque_cmd_msg(100, steer_req=1)))

    # Driver taps brake while moving -> controls_allowed=False, ALKA lateral remains allowed
    self._rx(self._motor_14_msg(True))
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._torque_cmd_msg(104, steer_req=1)))
    self.assertFalse(self._tx(self._gra_acc_01_msg(resume=1)))
    self.assertFalse(self._tx(self._gra_acc_01_msg(_set=1)))
    if self.SAFETY_PARAM & FLAG_VOLKSWAGEN_LONG_CONTROL:
      self.assertFalse(self._tx(self._acc_06_msg(0.0)))
      self.assertFalse(self._tx(self._acc_07_msg(0.0)))
      self.assertTrue(self._tx(self._acc_06_msg(3.01)))
      self.assertTrue(self._tx(self._acc_07_msg(3.01)))

    # Main switch off (TSK_Status=0) immediately blocks ALKA torque
    self._rx(self._tsk_status_msg(False, status=0))
    self.assertFalse(self._tx(self._torque_cmd_msg(100, steer_req=1)))

    # Bad checksum on TSK_06 immediately clears acc_main_on and blocks ALKA torque
    self._rx(self._tsk_status_msg(False, status=2))
    self._rx(self._speed_msg(30))
    self._set_prev_torque(0)
    self.assertTrue(self._tx(self._torque_cmd_msg(4, steer_req=1)))
    bad_tsk = libsafety_py.make_CANPacket(MSG_TSK_06, self.PT_BUS, b"\xFF\x00\x00\x02\x00\x00\x00\x00")
    self.assertFalse(self._rx(bad_tsk))
    self.assertFalse(self.safety.safety_a.state.acc_main_on)
    self.assertFalse(self._tx(self._torque_cmd_msg(4, steer_req=1)))

    # Lagging RX (>1s) via safety_tick() clears acc_main_on and blocks ALKA torque
    self._reset_safety_hooks()
    self.safety.set_timer(0)
    self._rx(self._tsk_status_msg(False, status=2))
    self._rx(self._speed_msg(30))
    self._set_prev_torque(0)
    self.assertTrue(self._tx(self._torque_cmd_msg(4, steer_req=1)))
    self.safety.set_timer(2_000_000)
    self.safety.safety_tick()
    self.assertFalse(self.safety.safety_a.state.acc_main_on)
    self.assertFalse(self._tx(self._torque_cmd_msg(4, steer_req=1)))


class TestVolkswagenMqbStockSafety(VolkswagenMqbStockMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = 0

  TX_MSGS = [[MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2], [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2]]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 2: [MSG_HCA_01, MSG_LDW_02]}

  def test_alka_disabled_without_flag(self):
    self._rx(self._tsk_status_msg(False, status=2))
    self._rx(self._speed_msg(30))
    self.safety.set_controls_allowed(0)
    self.assertFalse(self._tx(self._torque_cmd_msg(4, steer_req=1)))

  def test_aeb_and_uds_blocked_on_tx_and_forwarded_in_stock(self):
    self.safety.set_controls_allowed(1)
    self.assertFalse(self._tx(self._acc_10_msg()))
    self.assertFalse(self._tx(self._acc_15_msg()))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, UDS_TESTER_PRESENT)))
    self.assertEqual(self.PT_BUS, self.safety.safety_fwd_hook(self.CAM_BUS, MSG_ACC_10))
    self.assertEqual(self.PT_BUS, self.safety.safety_fwd_hook(self.CAM_BUS, MSG_ACC_15))


class TestVolkswagenMqbAebSpoofWithoutLongSafety(TestVolkswagenMqbStockSafety):
  """AEB_SPOOF without LONG_CONTROL must remain inactive and never allow 0x117/0x2A9/0x757 TX."""
  SAFETY_PARAM = FLAG_VOLKSWAGEN_AEB_SPOOF


class TestVolkswagenMqbLongSafety(VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_LONG_CONTROL

  TX_MSGS = [
    [MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 0], [MSG_ACC_06, 0], [MSG_ACC_07, 0],
  ]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 2: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07]}
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07), 2: (MSG_LH_EPS_03,)}

  def test_tier1_aeb_forwarding_and_tx_block(self):
    # Without AEB_SPOOF, Tier 1 forwards factory 0x117/0x2A9 from cam_bus -> pt_bus while blocking TX
    self.safety.set_controls_allowed(1)
    self.assertFalse(self._tx(self._acc_10_msg()))
    self.assertFalse(self._tx(self._acc_15_msg()))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, UDS_TESTER_PRESENT)))
    self.assertEqual(self.PT_BUS, self.safety.safety_fwd_hook(self.CAM_BUS, MSG_ACC_10))
    self.assertEqual(self.PT_BUS, self.safety.safety_fwd_hook(self.CAM_BUS, MSG_ACC_15))
    for blocked_addr in (MSG_ACC_02, MSG_ACC_06, MSG_ACC_07):
      self.assertEqual(-1, self.safety.safety_fwd_hook(self.CAM_BUS, blocked_addr))


class TestVolkswagenMqbAlkaStockSafety(VolkswagenMqbAlkaMixin, VolkswagenMqbStockMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_ALWAYS_ON_LATERAL

  TX_MSGS = [[MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2], [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2]]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 2: [MSG_HCA_01, MSG_LDW_02]}


class TestVolkswagenMqbAlkaLongSafety(VolkswagenMqbAlkaMixin, VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_LONG_CONTROL | FLAG_VOLKSWAGEN_ALWAYS_ON_LATERAL

  TX_MSGS = [
    [MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 0], [MSG_ACC_06, 0], [MSG_ACC_07, 0],
  ]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 2: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07]}
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07), 2: (MSG_LH_EPS_03,)}


class TestVolkswagenMqbRadarBus1StockSafety(VolkswagenMqbStockMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_RADAR_BUS1

  TX_MSGS = [[MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2], [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2]]
  FWD_BUS_LOOKUP = {0: 2, 1: 0, 2: 0}
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 1: [MSG_HCA_01, MSG_LDW_02], 2: [MSG_HCA_01, MSG_LDW_02]}


class TestVolkswagenMqbRadarBus1LongSafety(VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_LONG_CONTROL | FLAG_VOLKSWAGEN_RADAR_BUS1

  TX_MSGS = [
    [MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 0], [MSG_ACC_06, 0], [MSG_ACC_07, 0],
  ]
  FWD_BUS_LOOKUP = {0: 2, 1: 0, 2: 0}
  FWD_BLACKLISTED_ADDRS = {
    0: [MSG_LH_EPS_03],
    1: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07],
    2: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07],
  }
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07), 2: (MSG_LH_EPS_03,)}

  def test_radar_bus1_selective_forwarding(self):
    # Bus 1 -> pt_bus (0) forwards factory AEB (0x117, 0x2A9) and blocks radar ACC messages (0x122, 0x12E, 0x30C)
    self.assertEqual(0, self.safety.safety_fwd_hook(1, MSG_ACC_10))
    self.assertEqual(0, self.safety.safety_fwd_hook(1, MSG_ACC_15))
    for blocked in (MSG_ACC_02, MSG_ACC_06, MSG_ACC_07, MSG_HCA_01, MSG_LDW_02):
      self.assertEqual(-1, self.safety.safety_fwd_hook(1, blocked))
    # Bus 0 still forwards only to Bus 2 (never to Bus 1)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, MSG_ACC_10))


class TestVolkswagenMqbLongAebSpoofSafety(VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_LONG_CONTROL | FLAG_VOLKSWAGEN_AEB_SPOOF

  TX_MSGS = [
    [MSG_HCA_01, 0], [MSG_LDW_02, 0], [MSG_LH_EPS_03, 2],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 0], [MSG_ACC_06, 0], [MSG_ACC_07, 0],
    [MSG_ACC_10, 0], [MSG_ACC_15, 0], [MSG_FWD_RADAR_UDS, 0],
  ]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_LH_EPS_03], 2: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07]}
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07), 2: (MSG_LH_EPS_03,)}

  def test_aeb_spoof_and_uds_tester_present(self):
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      self.assertTrue(self._tx(self._acc_10_msg(bus=self.PT_BUS)))
      self.assertTrue(self._tx(self._acc_15_msg(bus=self.PT_BUS)))
      for wrong_bus in {0, 1, 2} - {self.PT_BUS}:
        self.assertFalse(self._tx(self._acc_10_msg(bus=wrong_bus)))
        self.assertFalse(self._tx(self._acc_15_msg(bus=wrong_bus)))

      # 0x757 UDS allows ONLY exact TesterPresent (02 3E 80 00 00 00 00 00) on PT_BUS
      self.assertTrue(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, UDS_TESTER_PRESENT)))
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, b"\x00" * 8)))
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, b"\x03\x28\x03\x01\x00\x00\x00\x00")))
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.PT_BUS, b"\x02\x3E\x80\x00\x00\x00\x00")))
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, self.CAM_BUS, UDS_TESTER_PRESENT)))


class TestVolkswagenMqbBusSwapStockSafety(VolkswagenMqbStockMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_BUS_SWAP
  PT_BUS = 2
  CAM_BUS = 0

  TX_MSGS = [[MSG_HCA_01, 2], [MSG_LDW_02, 2], [MSG_LH_EPS_03, 0], [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2]]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_HCA_01, MSG_LDW_02], 2: [MSG_LH_EPS_03]}
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_LH_EPS_03,), 2: (MSG_HCA_01, MSG_LDW_02)}


class TestVolkswagenMqbBusSwapLongSafety(VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = FLAG_VOLKSWAGEN_LONG_CONTROL | FLAG_VOLKSWAGEN_BUS_SWAP
  PT_BUS = 2
  CAM_BUS = 0

  TX_MSGS = [
    [MSG_HCA_01, 2], [MSG_LDW_02, 2], [MSG_LH_EPS_03, 0],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 2], [MSG_ACC_06, 2], [MSG_ACC_07, 2],
  ]
  FWD_BLACKLISTED_ADDRS = {0: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07], 2: [MSG_LH_EPS_03]}
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_LH_EPS_03,), 2: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07)}


class TestVolkswagenMqbBusSwapAllFlagsSafety(VolkswagenMqbAlkaMixin, VolkswagenMqbLongMixin, TestVolkswagenMqbSafetyBase):
  SAFETY_PARAM = (
    FLAG_VOLKSWAGEN_LONG_CONTROL
    | FLAG_VOLKSWAGEN_ALWAYS_ON_LATERAL
    | FLAG_VOLKSWAGEN_RADAR_BUS1
    | FLAG_VOLKSWAGEN_AEB_SPOOF
    | FLAG_VOLKSWAGEN_BUS_SWAP
  )
  PT_BUS = 2
  CAM_BUS = 0

  TX_MSGS = [
    [MSG_HCA_01, 2], [MSG_LDW_02, 2], [MSG_LH_EPS_03, 0],
    [MSG_GRA_ACC_01, 0], [MSG_GRA_ACC_01, 2],
    [MSG_ACC_02, 2], [MSG_ACC_06, 2], [MSG_ACC_07, 2],
    [MSG_ACC_10, 2], [MSG_ACC_15, 2], [MSG_FWD_RADAR_UDS, 2],
  ]
  FWD_BUS_LOOKUP = {0: 2, 1: 2, 2: 0}
  FWD_BLACKLISTED_ADDRS = {
    0: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07],
    1: [MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07],
    2: [MSG_LH_EPS_03],
  }
  RELAY_MALFUNCTION_ADDRS = {0: (MSG_LH_EPS_03,), 2: (MSG_HCA_01, MSG_LDW_02, MSG_ACC_02, MSG_ACC_06, MSG_ACC_07)}

  def test_swapped_bus1_and_aeb_spoof(self):
    self.assertEqual(2, self.safety.safety_fwd_hook(1, MSG_ACC_10))
    self.assertEqual(2, self.safety.safety_fwd_hook(1, MSG_ACC_15))
    self.assertEqual(-1, self.safety.safety_fwd_hook(1, MSG_ACC_06))
    self.assertTrue(self._tx(self._acc_10_msg(bus=2)))
    self.assertTrue(self._tx(self._acc_15_msg(bus=2)))
    self.assertTrue(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, 2, UDS_TESTER_PRESENT)))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, 2, b"\x00" * 8)))


class TestVolkswagenMqbReleaseBuild(unittest.TestCase):
  """Verify FLAG_VOLKSWAGEN_LONG_CONTROL and all M1 flags work WITHOUT -DALLOW_DEBUG."""

  def test_mqb_flags_without_allow_debug(self):
    libsafety_dir = Path(libsafety_py.libsafety_dir)
    before_os = set(libsafety_dir.glob("*.os"))
    so_path = None
    try:
      so_path = libsafety_py._build_libsafety(release=True)
      rel_safety = libsafety_py.ffi.dlopen(so_path)
      packer = common.CANPackerSafety("vw_mqb")

      all_non_swap = (
        FLAG_VOLKSWAGEN_LONG_CONTROL
        | FLAG_VOLKSWAGEN_ALWAYS_ON_LATERAL
        | FLAG_VOLKSWAGEN_RADAR_BUS1
        | FLAG_VOLKSWAGEN_AEB_SPOOF
      )
      self.assertEqual(0, rel_safety.set_safety_hooks(CarParams.SafetyModel.volkswagen, all_non_swap))
      rel_safety.init_tests()

      # Engage controls and verify longitudinal ACC_06, ACC_07, ACC_02, GRA_ACC_01, ACC_10, ACC_15, 0x757 TX
      rel_safety.set_controls_allowed(1)
      acc_06 = packer.make_can_msg_safety("ACC_06", 0, {"ACC_Sollbeschleunigung_02": 1.5})
      acc_07 = packer.make_can_msg_safety("ACC_07", 0, {"ACC_Sollbeschleunigung_02": -2.5, "ACC_Folgebeschl": 3.02})
      acc_02 = packer.make_can_msg_safety("ACC_02", 0, {})
      gra_01 = packer.make_can_msg_safety("GRA_ACC_01", 0, {"GRA_Tip_Wiederaufnahme": 1})
      acc_10 = packer.make_can_msg_safety("ACC_10", 0, {})
      acc_15 = common.make_msg(0, MSG_ACC_15, 8)
      uds_tp = libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, 0, UDS_TESTER_PRESENT)
      uds_bad = libsafety_py.make_CANPacket(MSG_FWD_RADAR_UDS, 0, b"\x00" * 8)

      self.assertTrue(rel_safety.safety_tx_hook(acc_06))
      self.assertTrue(rel_safety.safety_tx_hook(acc_07))
      self.assertTrue(rel_safety.safety_tx_hook(acc_02))
      self.assertTrue(rel_safety.safety_tx_hook(gra_01))
      self.assertTrue(rel_safety.safety_tx_hook(acc_10))
      self.assertTrue(rel_safety.safety_tx_hook(acc_15))
      self.assertTrue(rel_safety.safety_tx_hook(uds_tp))
      self.assertFalse(rel_safety.safety_tx_hook(uds_bad))

      # Radar Bus 1 selective forwarding works in release build
      self.assertEqual(0, rel_safety.safety_fwd_hook(1, MSG_ACC_10))
      self.assertEqual(-1, rel_safety.safety_fwd_hook(1, MSG_ACC_06))

      # ALKA works when controls_allowed=0 and TSK_Status=2 + vehicle_moving in release build
      rel_safety.set_controls_allowed(0)
      self.assertTrue(rel_safety.safety_rx_hook(packer.make_can_msg_safety("TSK_06", 0, {"TSK_Status": 2})))
      self.assertTrue(rel_safety.safety_rx_hook(packer.make_can_msg_safety("ESP_19", 0, {"ESP_HL_Radgeschw_02": 25})))
      hca_01 = packer.make_can_msg_safety("HCA_01", 0, {"HCA_01_LM_Offset": 4, "HCA_01_Sendestatus": 1})
      self.assertTrue(rel_safety.safety_tx_hook(hca_01))
    finally:
      if so_path and os.path.exists(so_path):
        os.unlink(so_path)
      for new_os in set(libsafety_dir.glob("*.os")) - before_os:
        new_os.unlink(missing_ok=True)


if __name__ == "__main__":
  unittest.main()
