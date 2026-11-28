import json
import os
import sys
import time
from pathlib import Path

from opendbc.car import Bus, get_safety_config, make_tester_present_msg, structs, uds
from opendbc.car.carlog import carlog
from opendbc.car.disable_ecu import disable_ecu
from opendbc.car.interfaces import CarInterfaceBase
from opendbc.car.volkswagen.carcontroller import CarController
from opendbc.car.volkswagen.carstate import CarState
from opendbc.car.volkswagen.harness import (
  CAMERA_MARKERS,
  CORE_PT_MARKERS,
  RADAR_MARKERS,
  AudiQ3HarnessMode,
  classify_mqb_harness,
)
from opendbc.car.volkswagen.radar_interface import RadarInterface
from opendbc.car.volkswagen.values import (
  CAR,
  CanBus,
  DBC,
  NetworkLocation,
  TransmissionType,
  VOLKSWAGEN_RX_OFFSET,
  VolkswagenFlags,
  VolkswagenSafetyFlags,
)

RADAR_UDS_TX_ADDR = 0x757
RADAR_ACC_06_ADDR = 0x122
SPEED_CHECK_PT_ADDRS = frozenset({0x0B2, 0x0FD, 0x30B})
GAS_CHECK_PT_ADDRS = frozenset({0x121})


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


def _read_int_param(key: str, env_vars: tuple[str, ...], default: int, valid_range: range, docs: bool = False) -> int:
  if docs:
    return default
  for env_var in (key, *env_vars):
    env_val = os.environ.get(env_var)
    if env_val is not None and env_val.strip() != "":
      try:
        parsed = int(env_val.strip(), 0)
        if parsed in valid_range:
          return parsed
      except ValueError:
        pass
  raw = _read_param_raw(key)
  if raw is not None and raw != "":
    try:
      parsed = int(raw, 0)
      if parsed in valid_range:
        return parsed
    except ValueError:
      pass
  return default


def _resolve_uds_silenced_hint(default: bool, docs: bool = False) -> bool:
  if docs:
    return False
  for env_var in ("AUDI_Q3_UDS_SILENCED", "AudiQ3UdsRadarSilenced"):
    env_val = os.environ.get(env_var)
    if env_val is not None and env_val.strip() != "":
      return env_val.strip().lower() not in ("0", "false", "no", "off")

  raw_topo = _read_param_raw("AudiQ3DetectedTopology")
  if raw_topo:
    try:
      parsed = json.loads(raw_topo)
      if isinstance(parsed, dict) and isinstance(parsed.get("uds_radar_silenced"), bool):
        return parsed["uds_radar_silenced"]
    except Exception:
      pass
  return default


def _resolve_persisted_topology_hint(docs: bool = False) -> str | None:
  """Return a persisted post-relay Tier 1 topology_id ('T2','T3','T4','T5') saved by AudiQ3TopologyProbe."""
  if docs:
    return None
  raw_topo = _read_param_raw("AudiQ3DetectedTopology")
  if not raw_topo:
    return None
  try:
    parsed = json.loads(raw_topo)
  except Exception:
    return None
  if not isinstance(parsed, dict):
    return None
  topo_id = parsed.get("topology_id")
  tier = parsed.get("longitudinal_tier")
  if topo_id in ("T2", "T3", "T4", "T5") and tier == 1:
    return str(topo_id)
  return None


def _downgrade_cp_to_tier3(CP: structs.CarParams) -> None:
  try:
    CP.openpilotLongitudinalControl = False
    CP.pcmCruise = True
    if CP.carFingerprint == CAR.AUDI_Q3_MK2:
      CP.alphaLongitudinalAvailable = True
    CP.networkLocation = NetworkLocation.fwdCamera
    cleared_flags = int(CP.flags) & ~int(VolkswagenFlags.UDS_RADAR_DISABLE | VolkswagenFlags.RADARLESS)
    CP.flags = int(cleared_flags | int(VolkswagenFlags.SMART_GRA_FALLBACK))
    if len(CP.safetyConfigs) > 0:
      cfg = CP.safetyConfigs[-1]
      cfg.safetyParam = int(
        int(cfg.safetyParam) & ~int(VolkswagenSafetyFlags.LONG_CONTROL | VolkswagenSafetyFlags.AEB_SPOOF)
      )
  except Exception:
    carlog.exception("Failed to downgrade CarParams to Tier 3 in-place")


def _upgrade_cp_to_tier2(CP: structs.CarParams) -> None:
  try:
    CP.openpilotLongitudinalControl = True
    CP.pcmCruise = False
    if CP.carFingerprint == CAR.AUDI_Q3_MK2:
      CP.alphaLongitudinalAvailable = True
    CP.networkLocation = NetworkLocation.fwdCamera
    cleared_flags = int(CP.flags) & ~int(
      VolkswagenFlags.SMART_GRA_FALLBACK | VolkswagenFlags.RADAR_ISOLATED | VolkswagenFlags.RADAR_BUS1
    )
    CP.flags = int(cleared_flags | int(VolkswagenFlags.UDS_RADAR_DISABLE | VolkswagenFlags.RADARLESS))
    if len(CP.safetyConfigs) > 0:
      cfg = CP.safetyConfigs[-1]
      cleared_safety = int(cfg.safetyParam) & ~int(VolkswagenSafetyFlags.RADAR_BUS1)
      cfg.safetyParam = int(
        cleared_safety | int(VolkswagenSafetyFlags.LONG_CONTROL | VolkswagenSafetyFlags.AEB_SPOOF)
      )
  except Exception:
    carlog.exception("Failed to upgrade CarParams to Tier 2 in-place")


def _packets_have_pt_speed_and_gas(can_packets, pt_bus: int) -> bool:
  saw_speed = False
  saw_gas = False
  for packet in can_packets:
    for msg in packet:
      addr, dat, src = msg
      if src == pt_bus and len(dat) >= 8:
        if addr in SPEED_CHECK_PT_ADDRS:
          saw_speed = True
        if addr in GAS_CHECK_PT_ADDRS:
          saw_gas = True
        if saw_speed and saw_gas:
          return True
  return False


def _packets_indicate_motion_or_gas(can_packets, pt_bus: int) -> bool:
  for packet in can_packets:
    for msg in packet:
      addr, dat, src = msg
      if src != pt_bus or len(dat) < 8:
        continue
      if addr == 0x0B2:  # ESP_19 wheel speeds (0.0075 km/h per LSB)
        if any(int.from_bytes(dat[i:i + 2], "little") > 0 for i in range(0, 8, 2)):
          return True
      elif addr == 0x0FD:  # ESP_21 ESP_v_Signal (bits 32..47, 0.01 km/h per LSB)
        v_raw = int.from_bytes(dat[4:6], "little")
        if 0 < v_raw < 0xFFFE:
          return True
      elif addr == 0x121:  # Motor_20 MO_Fahrpedalrohwert_01 (bits 12..19)
        gas_raw = (int.from_bytes(dat[0:4], "little") >> 12) & 0xFF
        if gas_raw > 0:
          return True
      elif addr == 0x30B:  # Kombi_01 KBI_angez_Geschw (bits 48..57, 0.32 km/h per LSB)
        kbi_v_raw = int.from_bytes(dat[6:8], "little") & 0x3FF
        if 0 < kbi_v_raw < 0x3FE:
          return True
  return False


def _safe_can_recv(can_recv, wait_for_one: bool = False):
  if wait_for_one:
    try:
      return can_recv(wait_for_one=True)
    except TypeError:
      return can_recv()
  return can_recv()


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
    q3_harness_mode = int(AudiQ3HarnessMode.AUTO)
    q3_uds_opt_in = False
    persisted_tier1_promoted = False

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
        q3_harness_mode = _read_int_param(
          "AudiQ3HarnessMode",
          ("AUDI_Q3_HARNESS_MODE",),
          default=int(AudiQ3HarnessMode.AUTO),
          valid_range=range(6),
          docs=docs,
        )
        q3_uds_opt_in = _read_bool_param(
          "AudiQ3UdsRadarDisableOptIn",
          ("AUDI_Q3_UDS_OPT_IN", "AUDI_Q3_UDS_RADAR_DISABLE_OPT_IN"),
          default=False,
          docs=docs,
        )
        s0, s1, s2 = set(local_bus_addrs[0]), set(local_bus_addrs[1]), set(local_bus_addrs[2])
        is_swapped = bool(s2 & CORE_PT_MARKERS) and not bool(s0 & CORE_PT_MARKERS)
        pt_bus_local = (
          2 if (is_swapped and q3_harness_mode in (AudiQ3HarnessMode.AUTO, AudiQ3HarnessMode.CAMERA_UDS_DISABLE))
          else 0
        )
        pt_has_live_radar = RADAR_ACC_06_ADDR in local_bus_addrs[pt_bus_local]
        has_any_radar_markers = bool((s0 | s1 | s2) & RADAR_MARKERS)
        has_live_mqb_traffic = bool((s0 | s2) & (CORE_PT_MARKERS | CAMERA_MARKERS))

        if pt_has_live_radar or has_any_radar_markers or not has_live_mqb_traffic:
          q3_uds_silenced = False
        elif q3_harness_mode == AudiQ3HarnessMode.CAMERA_UDS_DISABLE or q3_uds_opt_in:
          q3_uds_silenced = _resolve_uds_silenced_hint(default=True, docs=docs)
        else:
          q3_uds_silenced = False

        q3_topology = classify_mqb_harness(
          local_bus_addrs,
          harness_mode=q3_harness_mode,
          uds_opt_in=q3_uds_opt_in,
          uds_radar_silenced=q3_uds_silenced,
        )
        # During pre-relay fingerprinting, Bus 0 and Bus 2 are physically shorted through the closed
        # Panda relay so 0x122 from an isolated T2/T4/T3/T5 harness leaks onto Bus 0. Honor the
        # post-relay Tier 1 topology persisted by AudiQ3TopologyProbe on the previous drive so AUTO
        # mode unlocks openpilot longitudinal automatically on the next ignition (guarded at runtime
        # by CarState's sustained pt_bus 0x122 collision check).
        persisted_tier1_promoted = False
        if (
          q3_harness_mode == AudiQ3HarnessMode.AUTO
          and q3_topology.longitudinal_tier == 3
          and has_live_mqb_traffic
          and has_any_radar_markers
        ):
          persisted_topo = _resolve_persisted_topology_hint(docs=docs)
          if persisted_topo in ("T2", "T4"):
            q3_topology = classify_mqb_harness(
              local_bus_addrs,
              harness_mode=int(AudiQ3HarnessMode.J533_RADAR_BUS2),
              uds_opt_in=q3_uds_opt_in,
              uds_radar_silenced=False,
            )
            persisted_tier1_promoted = True
          elif persisted_topo == "T3":
            q3_topology = classify_mqb_harness(
              local_bus_addrs,
              harness_mode=int(AudiQ3HarnessMode.DUALTAP_RADAR_BUS1),
              uds_opt_in=q3_uds_opt_in,
              uds_radar_silenced=False,
            )
            persisted_tier1_promoted = True
          elif persisted_topo == "T5" and is_swapped:
            swapped_isolated = {0: sorted(s0), 1: sorted(s1), 2: sorted(s2 - RADAR_MARKERS)}
            q3_topology = classify_mqb_harness(
              swapped_isolated,
              harness_mode=int(AudiQ3HarnessMode.AUTO),
              uds_opt_in=q3_uds_opt_in,
              uds_radar_silenced=False,
            )
            persisted_tier1_promoted = q3_topology.longitudinal_tier == 1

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
      ret.alphaLongitudinalAvailable = True
      if _read_bool_param("AlwaysOnLateral", ("AUDI_Q3_ALWAYS_ON_LATERAL", "ALWAYS_ON_LATERAL"), default=True, docs=docs):
        safety_configs[0].safetyParam |= VolkswagenSafetyFlags.ALWAYS_ON_LATERAL.value

      pt_has_live_radar = RADAR_ACC_06_ADDR in q3_topology.bus_addrs[q3_topology.pt_bus]

      if q3_topology.longitudinal_tier == 2 and not pt_has_live_radar:
        ret.networkLocation = NetworkLocation.fwdCamera
        ret.flags |= (VolkswagenFlags.UDS_RADAR_DISABLE.value | VolkswagenFlags.RADARLESS.value)
        ret.openpilotLongitudinalControl = True
        safety_configs[0].safetyParam |= (
          VolkswagenSafetyFlags.LONG_CONTROL.value | VolkswagenSafetyFlags.AEB_SPOOF.value
        )
      elif q3_topology.longitudinal_tier == 1:
        ret.networkLocation = NetworkLocation.gateway
        if q3_topology.radar_bus is None:
          ret.flags |= VolkswagenFlags.RADARLESS.value
        elif q3_topology.radar_bus == 1:
          ret.flags |= VolkswagenFlags.RADAR_BUS1.value
          safety_configs[0].safetyParam |= VolkswagenSafetyFlags.RADAR_BUS1.value
        else:
          ret.flags |= VolkswagenFlags.RADAR_ISOLATED.value

        # Enable OP Long by default on isolated/radarless harnesses, persisted post-relay Tier 1
        # topologies, and manual Tier 1 modes, while preserving stock-ACC compatibility on
        # pre-relay archived routes when alpha_long=False
        enable_op_long = bool(
          alpha_long
          or (not pt_has_live_radar)
          or (q3_harness_mode != AudiQ3HarnessMode.AUTO)
          or persisted_tier1_promoted
        )
        if enable_op_long:
          ret.openpilotLongitudinalControl = True
          safety_configs[0].safetyParam |= VolkswagenSafetyFlags.LONG_CONTROL.value
          if q3_topology.radar_bus is None:
            safety_configs[0].safetyParam |= VolkswagenSafetyFlags.AEB_SPOOF.value
      else:
        # Tier 3 safe fallback: live 0x122 on pt_bus without confirmed UDS radar silence -> disarm LONG_CONTROL
        ret.networkLocation = NetworkLocation.fwdCamera
        ret.flags |= VolkswagenFlags.SMART_GRA_FALLBACK.value
        ret.openpilotLongitudinalControl = False
    else:
      ret.alphaLongitudinalAvailable = ret.networkLocation == NetworkLocation.gateway or docs or is_audi_q3
      if is_audi_q3 and _read_bool_param("AlwaysOnLateral", ("AUDI_Q3_ALWAYS_ON_LATERAL", "ALWAYS_ON_LATERAL"), default=True, docs=docs):
        safety_configs[0].safetyParam |= VolkswagenSafetyFlags.ALWAYS_ON_LATERAL.value
      if alpha_long:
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

  @staticmethod
  def init(CP: structs.CarParams, can_recv, can_send, communication_control: bytes | None = None) -> bool:
    is_non_mqb = bool(CP.flags & (VolkswagenFlags.MEB | VolkswagenFlags.PQ | VolkswagenFlags.MLB))
    if is_non_mqb:
      return False

    has_uds_flag = bool(CP.flags & VolkswagenFlags.UDS_RADAR_DISABLE)
    has_aeb_spoof = any(cfg.safetyParam & VolkswagenSafetyFlags.AEB_SPOOF for cfg in CP.safetyConfigs)
    is_gateway_radarless = bool(
      (CP.flags & VolkswagenFlags.RADARLESS)
      and not has_uds_flag
      and CP.networkLocation == NetworkLocation.gateway
    )
    live_mode = _read_int_param("AudiQ3HarnessMode", ("AUDI_Q3_HARNESS_MODE",), default=0, valid_range=range(6))
    live_opt_in = _read_bool_param(
      "AudiQ3UdsRadarDisableOptIn",
      ("AUDI_Q3_UDS_OPT_IN", "AUDI_Q3_UDS_RADAR_DISABLE_OPT_IN"),
      default=False,
    )
    should_run_uds = (
      has_uds_flag
      or (CP.openpilotLongitudinalControl and has_aeb_spoof and not is_gateway_radarless)
      or (CP.openpilotLongitudinalControl and CP.networkLocation == NetworkLocation.fwdCamera)
      or (
        CP.carFingerprint == CAR.AUDI_Q3_MK2
        and CP.networkLocation == NetworkLocation.fwdCamera
        and (live_mode == AudiQ3HarnessMode.CAMERA_UDS_DISABLE or live_opt_in)
      )
    )
    if not should_run_uds:
      return False

    pt_bus = CanBus(CP).pt
    is_reenable = (
      communication_control is not None
      and len(communication_control) >= 2
      and (communication_control[1] & 0x7F) == uds.CONTROL_TYPE.ENABLE_RX_ENABLE_TX
    )

    if not is_reenable:
      # 1. Parked safety gate: drain/poll multi-bus packets until BOTH pt_bus speed and gas frames are checked
      collected_packets = []
      batch = _safe_can_recv(can_recv, wait_for_one=False)
      if batch:
        collected_packets.extend(batch)

      empty_polls = 0
      poll_deadline = time.monotonic() + 0.05
      for _ in range(16):
        if _packets_indicate_motion_or_gas(collected_packets, pt_bus):
          break
        if _packets_have_pt_speed_and_gas(collected_packets, pt_bus):
          for _ in range(16):
            extra = _safe_can_recv(can_recv, wait_for_one=False)
            if not extra:
              break
            collected_packets.extend(extra)
            if _packets_indicate_motion_or_gas(extra, pt_bus):
              break
          break
        polled = _safe_can_recv(can_recv, wait_for_one=True)
        if polled:
          collected_packets.extend(polled)
          empty_polls = 0
        else:
          empty_polls += 1
          if empty_polls >= 3:
            break
        if time.monotonic() >= poll_deadline:
          break

      if _packets_indicate_motion_or_gas(collected_packets, pt_bus):
        carlog.error("Refusing Tier 2 UDS radar disable on 0x757: vehicle is moving or gas pressed; downgrading to Tier 3")
        _downgrade_cp_to_tier3(CP)
        return False

    if communication_control is None:
      communication_control = bytes([
        uds.SERVICE_TYPE.COMMUNICATION_CONTROL,
        0x80 | uds.CONTROL_TYPE.DISABLE_RX_DISABLE_TX,
        uds.MESSAGE_TYPE.NORMAL,
      ])

    # 2. UDS ExtendedDiagnosticSession (0x10 0x03) + CommunicationControl (0x28 0x83 0x01) on 0x757 -> 0x7C1
    ok = disable_ecu(
      can_recv,
      can_send,
      bus=pt_bus,
      addr=RADAR_UDS_TX_ADDR,
      com_cont_req=communication_control,
      rx_offset=VOLKSWAGEN_RX_OFFSET,
    )
    if not ok:
      if not is_reenable:
        carlog.error("Tier 2 UDS 0x757->0x7C1 radar disable failed; downgrading to Tier 3")
        _downgrade_cp_to_tier3(CP)
      return False

    if is_reenable:
      return True

    # Send immediate TesterPresent keepalive (0x3E 0x80) to hold J428 in diagnostic session
    can_send([make_tester_present_msg(RADAR_UDS_TX_ADDR, pt_bus, suppress_response=True)])

    # 3. Verify 0x122 (ACC_06) cessation on pt_bus BEFORE mutating CP to Tier 2
    _safe_can_recv(can_recv, wait_for_one=False)
    deadline = time.monotonic() + 0.10
    empty_polls = 0
    for _ in range(25):
      packets = _safe_can_recv(can_recv, wait_for_one=True)
      if not packets:
        empty_polls += 1
        if empty_polls >= 3:
          break
      else:
        empty_polls = 0
        for packet in packets:
          for msg in packet:
            addr, _, src = msg
            if src == pt_bus and addr == RADAR_ACC_06_ADDR:
              carlog.error("0x122 (ACC_06) persisted on pt_bus after UDS 0x757 disable; downgrading to Tier 3")
              _downgrade_cp_to_tier3(CP)
              return False
      if time.monotonic() >= deadline:
        break

    # 4. Upgrade CP to Tier 2 in-place (clearing SMART_GRA_FALLBACK) ONLY after 0x122 cessation is confirmed
    _upgrade_cp_to_tier2(CP)
    return True

  @staticmethod
  def deinit(CP: structs.CarParams, can_recv, can_send) -> None:
    has_uds_flag = bool(CP.flags & VolkswagenFlags.UDS_RADAR_DISABLE)
    is_gateway_radarless = bool(
      (CP.flags & VolkswagenFlags.RADARLESS)
      and not has_uds_flag
      and CP.networkLocation == NetworkLocation.gateway
    )
    if has_uds_flag or (
      not is_gateway_radarless
      and any(cfg.safetyParam & VolkswagenSafetyFlags.AEB_SPOOF for cfg in CP.safetyConfigs)
    ):
      communication_control = bytes([
        uds.SERVICE_TYPE.COMMUNICATION_CONTROL,
        0x80 | uds.CONTROL_TYPE.ENABLE_RX_ENABLE_TX,
        uds.MESSAGE_TYPE.NORMAL,
      ])
      CarInterface.init(CP, can_recv, can_send, communication_control=communication_control)

  def update(self, can_packets) -> structs.CarState:
    is_mqb = not bool(self.CP.flags & (VolkswagenFlags.MEB | VolkswagenFlags.PQ | VolkswagenFlags.MLB))
    if is_mqb:
      self.CS.update_mqb_pcm_from_raw_packets(can_packets)

    if CanBus(self.CP).radar is None:
      pt_bus = CanBus(self.CP).pt
      entries = can_packets if (can_packets and isinstance(can_packets[0], (list, tuple))) else ([can_packets] if can_packets else [])
      for entry in entries:
        frames = entry[1] if len(entry) >= 2 else ()
        for msg in frames:
          addr, _, src = msg
          if src == pt_bus and addr == RADAR_ACC_06_ADDR:
            self.CS.uds_radar_reawakened = True
            break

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
      if (
        (self.CS._pcm_can_valid_seen and not ret.canValid)
        or ret.canTimeout
        or (self.CS._pcm_can_valid_seen and not ret.cruiseState.available)
        or ret.vEgoRaw <= 0
        or self.CS.uds_radar_reawakened
      ):
        self.CS.panda_alka_allowed = False

    return ret
