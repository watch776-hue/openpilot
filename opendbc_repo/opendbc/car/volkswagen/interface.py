import os
import sys
from pathlib import Path

from opendbc.car import Bus, get_safety_config, structs
from opendbc.car.interfaces import CarInterfaceBase
from opendbc.car.volkswagen.carcontroller import CarController
from opendbc.car.volkswagen.carstate import CarState
from opendbc.car.volkswagen.harness import classify_mqb_harness
from opendbc.car.volkswagen.radar_interface import RadarInterface
from opendbc.car.volkswagen.values import (
  CAR,
  CanBus,
  DBC,
  NetworkLocation,
  TransmissionType,
  VolkswagenFlags,
  VolkswagenSafetyFlags,
)

RADAR_ACC_06_ADDR = 0x122


def apply_q3_j533_firmware_limits(CP: structs.CarParams) -> bool:
  """Return whether the Q3 firmware compatibility check selected dashcam mode."""
  if CP.carFingerprint != CAR.AUDI_Q3_MK2:
    return False
  # The bundled upstream firmware routes powertrain on 0 and isolated radar on 2.
  # Only LONG_CONTROL is defined for its Volkswagen MQB safety model.
  unsupported = (VolkswagenFlags.BUS_SWAP | VolkswagenFlags.RADAR_BUS1 |
                 VolkswagenFlags.RADARLESS | VolkswagenFlags.UDS_RADAR_DISABLE)
  if (CP.networkLocation == NetworkLocation.gateway and CP.flags & VolkswagenFlags.RADAR_ISOLATED
      and not CP.flags & unsupported and len(CP.safetyConfigs) == 1
      and CP.safetyConfigs[0].safetyModel == structs.CarParams.SafetyModel.volkswagen
      and not (CP.safetyConfigs[0].safetyParam & ~int(VolkswagenSafetyFlags.LONG_CONTROL))):
    return False
  CP.dashcamOnly = True
  CP.passive = True
  CP.openpilotLongitudinalControl = False
  CP.alphaLongitudinalAvailable = False
  CP.safetyConfigs = [get_safety_config(structs.CarParams.SafetyModel.noOutput)]
  return True


def _read_param_raw(key: str) -> str | None:
  prefix = os.environ.get("OPENPILOT_PREFIX", "d").lstrip("/") or "d"
  candidate_roots: list[Path] = []
  if params_root := os.environ.get("PARAMS_ROOT"):
    candidate_roots.append(Path(params_root))
  else:
    home = os.environ.get("HOME")
    op_prefix = os.environ.get("OPENPILOT_PREFIX", "")
    if home:
      candidate_roots.append(Path(f"{home}/.comma{op_prefix}/params"))
    candidate_roots.append(Path("/data/params"))

  for root in candidate_roots:
    for key_file in (root / prefix / key, root / key):
      try:
        if key_file.is_file():
          return key_file.read_text(encoding="utf-8", errors="ignore").strip()
      except OSError:
        pass

  params_mod = sys.modules.get("openpilot.common.params")
  if params_mod is not None:
    params_cls = getattr(params_mod, "Params", None)
    if params_cls is not None:
      inst = None
      try:
        inst = params_cls()
      except Exception:
        inst = None
      if inst is not None:
        try:
          try:
            val = inst.get(key)
          except TypeError:
            val = None
          if hasattr(val, "_mock_name"):
            val = None
          if val is None or val == b"":
            val = inst.get(key, return_default=True)
            if hasattr(val, "_mock_name"):
              val = None
          if val is not None:
            if isinstance(val, bytes):
              return val.decode("utf-8", errors="ignore").strip()
            if isinstance(val, bool):
              return "1" if val else "0"
            return str(val).strip()
        except Exception:
          try:
            if hasattr(inst, "get_param_path"):
              p = Path(inst.get_param_path(key))
              if p.is_file():
                return p.read_text(encoding="utf-8", errors="ignore").strip()
          except Exception:
            pass
  return None


def _read_bool_param(key: str, env_vars: tuple[str, ...], default: bool, docs: bool = False) -> bool:
  if docs:
    return default
  for env_var in (key, *env_vars):
    env_val = os.environ.get(env_var)
    if env_val is not None and env_val.strip() != "":
      return env_val.strip().lower() not in ("0", "false", "no", "off")

  params_mod = sys.modules.get("openpilot.common.params")
  if params_mod is not None:
    params_cls = getattr(params_mod, "Params", None)
    if params_cls is not None:
      try:
        inst = params_cls()
        is_mocked_get_bool = (
          type(inst).__module__ != "openpilot.common.params"
          or hasattr(inst, "_mock_name")
          or hasattr(inst.get_bool, "_mock_name")
          or getattr(inst.get_bool, "__module__", "") != "openpilot.common.params"
        )
        if is_mocked_get_bool:
          bval = inst.get_bool(key)
          if isinstance(bval, bool):
            return bval
          if isinstance(bval, (int, str, bytes)) and not hasattr(bval, "_mock_name"):
            s = bval.decode("utf-8", errors="ignore").strip() if isinstance(bval, bytes) else str(bval).strip()
            if s != "":
              return s.lower() not in ("0", "false", "no", "off")
      except Exception:
        pass

  raw = _read_param_raw(key)
  if raw is not None and raw != "":
    return raw.lower() not in ("0", "false", "no", "off")
  return default


class CarInterface(CarInterfaceBase):
  CarState = CarState
  CarController = CarController
  RadarInterface = RadarInterface
  CS: CarState
  CC: CarController

  DRIVABLE_GEARS = (structs.CarState.GearShifter.eco, structs.CarState.GearShifter.sport,
                    structs.CarState.GearShifter.manumatic)

  @staticmethod
  def _get_params(ret: structs.CarParams, candidate: CAR, fingerprint, car_fw, alpha_long, is_release, docs) -> structs.CarParams:
    ret.brand = "volkswagen"
    ret.radarUnavailable = Bus.radar not in DBC[candidate]

    base_can = CanBus(fingerprint=fingerprint)
    offset = base_can.offset
    is_audi_q3 = (candidate == CAR.AUDI_Q3_MK2)
    q3_topology = None

    if ret.flags & VolkswagenFlags.PQ:
      # Set global PQ35/PQ46/NMS parameters
      safety_configs = [get_safety_config(structs.CarParams.SafetyModel.volkswagenPq)]
      if 0x3BA in fingerprint.get(offset + 0, {}):  # SWA_1
        ret.flags |= VolkswagenFlags.HAS_BSM.value

      if 0x440 in fingerprint.get(offset + 0, {}) or docs:  # Getriebe_1
        ret.transmissionType = TransmissionType.automatic
      else:
        ret.transmissionType = TransmissionType.manual

      if any(msg in fingerprint.get(offset + 1, {}) for msg in (0x1A0, 0xC2)):  # Bremse_1, Lenkwinkel_1
        ret.networkLocation = NetworkLocation.gateway
      else:
        ret.networkLocation = NetworkLocation.fwdCamera

      ret.dashcamOnly = is_release  # Release support needs HCA timeout fix, safety validation

    elif ret.flags & VolkswagenFlags.MLB:
      # Set global MLB parameters
      safety_configs = [get_safety_config(structs.CarParams.SafetyModel.volkswagenMlb)]
      if 0x30F in fingerprint.get(offset + 0, {}):  # SWA_01
        ret.flags |= VolkswagenFlags.HAS_BSM.value
      ret.networkLocation = NetworkLocation.gateway
      ret.dashcamOnly = is_release  # Release support needs HCA timeout fix, safety validation, revised J533 harness

    elif ret.flags & VolkswagenFlags.MEB:
      # Set global MEB parameters
      safety_configs = [get_safety_config(structs.CarParams.SafetyModel.volkswagenMeb)]
      if ret.flags & VolkswagenFlags.MEB_GEN2:
        safety_configs[0].safetyParam |= VolkswagenSafetyFlags.MEB_ALT_CRC.value

      ret.transmissionType = TransmissionType.direct
      ret.steerControlType = structs.CarParams.SteerControlType.curvature
      ret.steerAtStandstill = True

      ret.lateralTuning.init('pid')
      ret.lateralTuning.pid.kpBP = [10., 40.]
      ret.lateralTuning.pid.kpV = [0., 1.45]
      ret.lateralTuning.pid.kiBP = [10., 40.]
      ret.lateralTuning.pid.kiV = [0., 0.12]
      ret.lateralTuning.pid.kf = 1.

      if any(msg in fingerprint.get(offset + 1, {}) for msg in (0x520, 0x86, 0xFD, 0x13D)):  # Airbag_02, LWI_01, ESP_21, QFK_01
        ret.networkLocation = NetworkLocation.gateway
      else:
        ret.networkLocation = NetworkLocation.fwdCamera
        ret.radarUnavailable = True

      if 0x24C in fingerprint.get(offset + 0, {}):  # MEB_Side_Assist_01
        ret.flags |= VolkswagenFlags.HAS_BSM.value

      if 0x25D in fingerprint.get(offset + 0, {}):  # KLR_01
        ret.flags |= VolkswagenFlags.STOCK_KLR_PRESENT.value
      if 0x3DC in fingerprint.get(offset + 0, {}):  # Gateway_73
        ret.flags |= VolkswagenFlags.ALT_GEAR.value

      # only allow gateway harness to escalate Emergency Assist
      ret.dashcamOnly = ret.networkLocation == NetworkLocation.fwdCamera and not docs

    else:
      # Set global MQB parameters
      safety_configs = [get_safety_config(structs.CarParams.SafetyModel.volkswagen)]
      local_bus_addrs = {b: list(fingerprint.get(offset + b, {}).keys()) for b in (0, 1, 2)}

      if is_audi_q3 and not docs:
        # Derive routing from live traffic. Cached and manually forced modes cannot grant controls.
        q3_topology = classify_mqb_harness(local_bus_addrs)
        pt_bus = offset + q3_topology.pt_bus
        cam_bus = offset + q3_topology.cam_bus

        if q3_topology.pt_bus == 2:
          ret.flags |= VolkswagenFlags.BUS_SWAP.value
          safety_configs[0].safetyParam |= VolkswagenSafetyFlags.BUS_SWAP.value

        if q3_topology.bsm_bus is not None:
          ret.flags |= VolkswagenFlags.HAS_BSM.value
          if q3_topology.bsm_bus == 0:
            ret.flags |= VolkswagenFlags.BSM_BUS0.value
          elif q3_topology.bsm_bus == 1:
            ret.flags |= VolkswagenFlags.BSM_BUS1.value
          elif q3_topology.bsm_bus == 2:
            ret.flags |= VolkswagenFlags.BSM_BUS2.value

        if 0x187 in fingerprint.get(pt_bus, {}):  # Motor_EV_01
          ret.transmissionType = TransmissionType.direct
        else:
          ret.transmissionType = TransmissionType.automatic

        if 0x126 in fingerprint.get(cam_bus, {}):  # HCA_01
          ret.flags |= VolkswagenFlags.STOCK_HCA_PRESENT.value
        if 0x6B8 in fingerprint.get(pt_bus, {}):  # Kombi_03
          ret.flags |= VolkswagenFlags.KOMBI_PRESENT.value

      else:
        if any(0x30F in fingerprint.get(offset + b, {}) for b in (0, 1, 2)):  # SWA_01
          ret.flags |= VolkswagenFlags.HAS_BSM.value

        if 0xAD in fingerprint.get(offset + 0, {}) or docs or is_audi_q3:  # Getriebe_11
          ret.transmissionType = TransmissionType.automatic
        elif 0x187 in fingerprint.get(offset + 0, {}):  # Motor_EV_01
          ret.transmissionType = TransmissionType.direct
        else:
          ret.transmissionType = TransmissionType.manual

        if any(msg in fingerprint.get(offset + 1, {}) for msg in (0x40, 0x86, 0xB2, 0xFD)):  # Airbag_01, LWI_01, ESP_19, ESP_21
          ret.networkLocation = NetworkLocation.gateway
        else:
          ret.networkLocation = NetworkLocation.fwdCamera

        if 0x126 in fingerprint.get(offset + 2, {}):  # HCA_01
          ret.flags |= VolkswagenFlags.STOCK_HCA_PRESENT.value
        if 0x6B8 in fingerprint.get(offset + 0, {}):  # Kombi_03
          ret.flags |= VolkswagenFlags.KOMBI_PRESENT.value

    # Global lateral tuning defaults, can be overridden per-vehicle

    ret.steerLimitTimer = 0.4
    use_q3_torque = is_audi_q3 and _read_bool_param(
      "AudiQ3TorqueController",
      ("AUDI_Q3_TORQUE_CONTROLLER", "AUDI_Q3_TORQUE_CONTROL"),
      default=True,
      docs=docs,
    )
    if ret.flags & VolkswagenFlags.PQ or ret.flags & VolkswagenFlags.MLB:
      ret.steerActuatorDelay = 0.2
      CarInterfaceBase.configure_torque_tune(candidate, ret.lateralTuning)
    elif ret.flags & VolkswagenFlags.MEB:
      ret.steerActuatorDelay = 0.3
    elif use_q3_torque:
      ret.steerActuatorDelay = 0.1
      CarInterfaceBase.configure_torque_tune(candidate, ret.lateralTuning)
    else:
      ret.steerActuatorDelay = 0.1
      ret.lateralTuning.init('pid')
      ret.lateralTuning.pid.kpBP = [0.]
      ret.lateralTuning.pid.kiBP = [0.]
      ret.lateralTuning.pid.kf = 0.00006
      ret.lateralTuning.pid.kpV = [0.6]
      ret.lateralTuning.pid.kiV = [0.2]

    # Global longitudinal tuning & Audi Q3 3-tier topology configuration

    if ret.flags & VolkswagenFlags.MEB:
      ret.openpilotLongitudinalControl = True
      ret.longitudinalActuatorDelay = 0.3
    elif is_audi_q3 and not docs and q3_topology is not None:
      radar_bus = q3_topology.radar_bus
      has_isolated_radar = (radar_bus is not None and radar_bus != q3_topology.pt_bus
                            and RADAR_ACC_06_ADDR in local_bus_addrs[radar_bus]
                            and RADAR_ACC_06_ADDR not in local_bus_addrs[q3_topology.pt_bus])
      ret.networkLocation = NetworkLocation.gateway if has_isolated_radar else NetworkLocation.fwdCamera
      if has_isolated_radar:
        if radar_bus == 1:
          ret.flags |= VolkswagenFlags.RADAR_BUS1.value
          safety_configs[0].safetyParam |= VolkswagenSafetyFlags.RADAR_BUS1.value
        else:
          ret.flags |= VolkswagenFlags.RADAR_ISOLATED.value
      ret.alphaLongitudinalAvailable = has_isolated_radar and not is_release
      ret.openpilotLongitudinalControl = ret.alphaLongitudinalAvailable and alpha_long
      if ret.openpilotLongitudinalControl:
        safety_configs[0].safetyParam |= VolkswagenSafetyFlags.LONG_CONTROL.value
      if radar_bus is None or RADAR_ACC_06_ADDR not in local_bus_addrs[radar_bus]:
        ret.dashcamOnly = True
    else:
      ret.alphaLongitudinalAvailable = ret.networkLocation == NetworkLocation.gateway or docs or is_audi_q3
      if alpha_long and not (is_audi_q3 and is_release):
        ret.openpilotLongitudinalControl = True
        safety_configs[0].safetyParam |= VolkswagenSafetyFlags.LONG_CONTROL.value
        if ret.transmissionType == TransmissionType.manual:
          ret.minEnableSpeed = 4.5

    # Per-vehicle overrides

    if candidate == CAR.PORSCHE_MACAN_MK1:
      ret.steerActuatorDelay = 0.07
    elif is_audi_q3:
      ret.minEnableSpeed = -1.0

    ret.pcmCruise = not ret.openpilotLongitudinalControl
    ret.stopAccel = -0.55
    ret.autoResumeSng = ret.minEnableSpeed == -1

    CAN = CanBus(fingerprint=fingerprint)
    if CAN.pt >= 4:
      safety_configs.insert(0, get_safety_config(structs.CarParams.SafetyModel.noOutput))
    ret.safetyConfigs = safety_configs

    return ret

  def update(self, can_packets) -> structs.CarState:
    is_mqb = not bool(self.CP.flags & (VolkswagenFlags.MEB | VolkswagenFlags.PQ | VolkswagenFlags.MLB))
    if is_mqb:
      self.CS.update_mqb_pcm_from_raw_packets(can_packets)

    bus = self.CS.CAN
    if bus.radar is None or (self.CP.openpilotLongitudinalControl and bus.radar != bus.pt):
      # A physical radar sending ACC control on our output bus owns that bus for this drive.
      if any(src == bus.pt and addr == RADAR_ACC_06_ADDR for _, frames in can_packets for addr, _, src in frames):
        self.CS.uds_radar_reawakened = True

    ret = super().update(can_packets)
    if is_mqb:
      if ret.canValid:
        self.CS._pcm_can_valid_seen = True
      if (
        (self.CS._pcm_can_valid_seen and not ret.canValid)
        or ret.canTimeout
        or ret.accFaulted
      ):
        self.CS.pcm_controls_allowed = False
        self.CS._op_disengaged_latch = True
        self.CS.panda_op_controls_allowed = False
      elif self.CS._pcm_can_valid_seen and (not ret.cruiseState.enabled or not ret.cruiseState.available):
        self.CS.pcm_controls_allowed = False
      if self.CS._pcm_can_valid_seen and not ret.cruiseState.available:
        self.CS._op_disengaged_latch = True
        self.CS.panda_op_controls_allowed = False

    return ret
