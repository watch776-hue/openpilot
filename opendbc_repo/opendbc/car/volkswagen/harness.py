import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any


class AudiQ3HarnessMode(IntEnum):
  AUTO = 0
  J533_RADAR_BUS2 = 1
  DUALTAP_RADAR_BUS1 = 2
  CAMERA_UDS_DISABLE = 3
  CAMERA_STOCK_ACC_SMART_SPEED = 4
  RADARLESS_FORCE_OP_LONG = 5


VALID_BUS_INDICES = (0, 1, 2)
VALID_TOPOLOGY_IDS = ("T1", "T2", "T3", "T4", "T5", "T_RADARLESS")

# Core MQB Gateway / Powertrain / Extended CAN messages present on pt_bus
CORE_PT_MARKERS = frozenset({
  0x040,  # Airbag_01
  0x086,  # LWI_01
  0x09F,  # LH_EPS_03
  0x0AD,  # Getriebe_11
  0x0B2,  # ESP_19
  0x0FD,  # ESP_21
  0x106,  # ESP_05
  0x120,  # TSK_06
  0x121,  # Motor_20
  0x12B,  # GRA_ACC_01
  0x3BE,  # Motor_14
  0x3C0,  # Klemmen_Status_01
})

# Messages originating exclusively from R242 front driver-assistance camera on cam_bus
CAMERA_MARKERS = frozenset({
  0x126,  # HCA_01
  0x397,  # LDW_02
})

# Messages originating from J428 front ACC radar
RADAR_PRIMARY_ADDR = 0x122  # ACC_06 (50Hz primary longitudinal control)
RADAR_MARKERS = frozenset({
  0x117,  # ACC_10 (50Hz FCW/AEB)
  0x122,  # ACC_06 (50Hz ACC control)
  0x12E,  # ACC_07 (50Hz ACC hold/launch)
  0x2A9,  # ACC_15 (5Hz AEB HUD)
  0x30C,  # ACC_02 (16.7Hz ACC HUD)
})

BSM_ADDR = 0x30F  # SWA_01 (20Hz Side Assist / Blind Spot Monitor)


@dataclass(frozen=True)
class MQBHarnessTopology:
  topology_id: str                 # "T1", "T2", "T3", "T4", "T5", "T_RADARLESS"
  harness_mode: int                # 0..5 (AudiQ3HarnessMode value)
  pt_bus: int                      # Physical CAN bus index (0 or 2)
  cam_bus: int                     # Physical CAN bus index (2 or 0)
  radar_bus: int | None            # Physical CAN bus index (0, 1, 2, or None)
  bsm_bus: int | None              # Physical CAN bus index (0, 1, 2, or None where 0x30F SWA_01 is seen)
  longitudinal_tier: int           # 1 = Native OP Long E2E, 2 = UDS Disable E2E, 3 = Stock ACC + GRA_ACC_01
  uds_radar_silenced: bool         # True when Tier 2 UDS 0x757->0x7C1 probe confirmed 0x122 stopped on pt_bus
  bus_addrs: dict[int, list[int]]  # Observed hex/int CAN IDs per bus {0: [...], 1: [...], 2: [...]}
  summary_zh_tw: str               # Human-readable Traditional Chinese status & wiring guidance

  @property
  def openpilot_longitudinal_enabled(self) -> bool:
    return self.longitudinal_tier in (1, 2)

  def to_detected_topology_dict(self, *, openpilot_longitudinal_enabled: bool | None = None) -> dict[str, Any]:
    return detected_topology_to_dict(self, openpilot_longitudinal_enabled=openpilot_longitudinal_enabled)

  def to_detected_topology_json(self, *, openpilot_longitudinal_enabled: bool | None = None) -> str:
    return serialize_detected_topology(self, openpilot_longitudinal_enabled=openpilot_longitudinal_enabled)


def _normalize_can_addr(raw_addr: Any) -> int:
  if isinstance(raw_addr, bool):
    raise ValueError(f"Invalid boolean CAN address: {raw_addr!r}")
  if isinstance(raw_addr, int):
    addr = raw_addr
  elif isinstance(raw_addr, str):
    token = raw_addr.strip()
    if not token:
      raise ValueError("Empty CAN address string")
    try:
      addr = int(token, 0)
    except ValueError as exc:
      raise ValueError(f"Invalid CAN address string: {raw_addr!r}") from exc
  else:
    raise ValueError(f"Invalid CAN address type {type(raw_addr).__name__}: {raw_addr!r}")

  if addr < 0 or addr > 0x1FFFFFFF:
    raise ValueError(f"CAN address out of 29-bit range [0, 0x1FFFFFFF]: {addr:#x}")
  return addr


def _normalize_bus_index(raw_bus: Any) -> int:
  if isinstance(raw_bus, bool):
    raise ValueError(f"Invalid boolean CAN bus index: {raw_bus!r}")
  if isinstance(raw_bus, int):
    bus = raw_bus
  elif isinstance(raw_bus, str) and raw_bus in ("0", "1", "2"):
    bus = int(raw_bus)
  else:
    raise ValueError(f"Invalid CAN bus index {raw_bus!r}; expected one of {VALID_BUS_INDICES}")

  if bus not in VALID_BUS_INDICES:
    raise ValueError(f"CAN bus index {bus} out of valid range {VALID_BUS_INDICES}")
  return bus


def _normalize_bus_addrs(bus_addrs: Mapping[int, Iterable[int]]) -> dict[int, list[int]]:
  if not isinstance(bus_addrs, Mapping):
    raise ValueError(f"bus_addrs must be a Mapping, got {type(bus_addrs).__name__}")

  normalized: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
  for raw_bus, raw_addrs in bus_addrs.items():
    bus = _normalize_bus_index(raw_bus)
    if raw_addrs is None or isinstance(raw_addrs, (str, bytes, bytearray)):
      raise ValueError(f"Addresses for bus {bus} must be an iterable of ints, got {type(raw_addrs).__name__}")
    if isinstance(raw_addrs, Mapping):
      addr_iter = raw_addrs.keys()
    elif isinstance(raw_addrs, Iterable):
      addr_iter = raw_addrs
    else:
      raise ValueError(f"Addresses for bus {bus} must be iterable, got {type(raw_addrs).__name__}")

    for raw_addr in addr_iter:
      normalized[bus].add(_normalize_can_addr(raw_addr))

  return {b: sorted(normalized[b]) for b in VALID_BUS_INDICES}


def _resolve_bsm_bus(
  normalized: Mapping[int, list[int]],
  pt_bus: int,
  cam_bus: int,
  radar_bus: int | None,
) -> int | None:
  bsm_buses = [b for b in VALID_BUS_INDICES if BSM_ADDR in normalized[b]]
  if not bsm_buses:
    return None
  if len(bsm_buses) == 1:
    return bsm_buses[0]
  if radar_bus == cam_bus and cam_bus in bsm_buses:
    return cam_bus
  if pt_bus in bsm_buses:
    return pt_bus
  return bsm_buses[0]


def _build_summary_zh_tw(
  topology_id: str,
  harness_mode: int,
  pt_bus: int,
  cam_bus: int,
  radar_bus: int | None,
  bsm_bus: int | None,
  longitudinal_tier: int,
  uds_opt_in: bool,
  uds_radar_silenced: bool,
) -> str:
  mode_label = "自動偵測" if harness_mode == AudiQ3HarnessMode.AUTO else f"手動模式 {harness_mode} ({AudiQ3HarnessMode(harness_mode).name})"
  bsm_label = f"Bus {bsm_bus}" if bsm_bus is not None else "未偵測到 (0x30F)"
  radar_label = f"Bus {radar_bus}" if radar_bus is not None else "無原廠雷達 / 已靜默"

  if longitudinal_tier == 1:
    if topology_id == "T2":
      desc = "4 線 Extended-CAN 繼電器隔離線束（雷達與鏡頭位於 Bus 2，保留原廠 ACC_10 AEB 轉發）"
    elif topology_id == "T3":
      desc = "雙分接客製化線束（雷達獨立隔離於 Bus 1，保留 Bus 1 -> Bus 0 原廠 ACC_10 AEB 選擇性轉發）"
    elif topology_id == "T4":
      desc = "標準 6 線 J533 閘道器線束（Bus 1 含動力 CAN，雷達隔離於 Bus 2，保留原廠 AEB）"
    elif topology_id == "T5":
      desc = "Bus 0 / Bus 2 反向接法線束（已自動啟用 BUS_SWAP 邏輯對調與原生 E2E 縱向控制）"
    else:
      desc = "無雷達模式（T_RADARLESS，由 openpilot 完整接管 E2E 縱向與 ACC_10/15 狀態訊號）"
    tier_text = "Tier 1 原生 openpilot E2E 縱向全自動控制（支援紅燈自動煞停、綠燈自動起步、彎道提前減速）"
  elif longitudinal_tier == 2:
    desc = "前擋鏡頭線束 + 駐車 UDS (0x757->0x7C1) 雷達靜默成功（0x122 已停止發送，啟用 2Hz TesterPresent 與 ACC_10/15 模擬）"
    tier_text = "Tier 2 UDS 雷達靜默 E2E 縱向全自動控制（注意：原廠雷達硬體 AEB 於此模式停用，由視覺縱向煞車接管）"
  else:
    if uds_opt_in or harness_mode == AudiQ3HarnessMode.CAMERA_UDS_DISABLE:
      desc = "前擋鏡頭線束（Bus 0 仍偵測到原廠雷達 0x122 訊號或尚未完成駐車 UDS 靜默，已安全自動降級防故障）"
    else:
      desc = "前擋鏡頭線束（原廠雷達 0x122 位於 Bus 0，未隔離雷達；建議改接 J533 Extended-CAN 隔離線束以解鎖 Tier 1 原生 E2E）"
    tier_text = "Tier 3 安全原廠 ACC + GRA_ACC_01 智慧彎道減速與紅綠燈/塞車自動起步輔助（零繼電器衝突故障）"

  return (
    f"[{topology_id} | {mode_label}] {tier_text}。"
    + f"{desc}（路由：PT=Bus {pt_bus}, CAM=Bus {cam_bus}, Radar={radar_label}, BSM={bsm_label}"
    + f"{', UDS靜默=已確認' if uds_radar_silenced else ''}）"
  )


def classify_mqb_harness(
  bus_addrs: Mapping[int, Iterable[int]],
  harness_mode: int = 0,
  uds_opt_in: bool = False,
  uds_radar_silenced: bool = False,
) -> MQBHarnessTopology:
  if isinstance(harness_mode, bool) or not isinstance(harness_mode, int):
    raise ValueError(f"harness_mode must be an integer in 0..5, got {harness_mode!r}")
  if harness_mode not in (0, 1, 2, 3, 4, 5):
    raise ValueError(f"harness_mode {harness_mode} out of range; expected 0..5")

  normalized = _normalize_bus_addrs(bus_addrs)
  s0, s1, s2 = set(normalized[0]), set(normalized[1]), set(normalized[2])
  bus1_has_pt = bool(s1 & CORE_PT_MARKERS) or len(s1 - {BSM_ADDR}) > 0

  mode = AudiQ3HarnessMode(harness_mode)
  if mode == AudiQ3HarnessMode.J533_RADAR_BUS2:
    topology_id = "T4" if bus1_has_pt else "T2"
    pt_bus, cam_bus, radar_bus = 0, 2, 2
    longitudinal_tier = 1
    silenced = False

  elif mode == AudiQ3HarnessMode.DUALTAP_RADAR_BUS1:
    topology_id = "T3"
    pt_bus, cam_bus, radar_bus = 0, 2, 1
    longitudinal_tier = 1
    silenced = False

  elif mode == AudiQ3HarnessMode.CAMERA_UDS_DISABLE:
    if bool(s2 & CORE_PT_MARKERS) and not bool(s0 & CORE_PT_MARKERS):
      topology_id = "T5"
      pt_bus, cam_bus = 2, 0
      silenced = bool(uds_radar_silenced)
      radar_bus = None if (silenced and not bool((s0 | s1 | s2) & RADAR_MARKERS)) else 2
      longitudinal_tier = 2 if silenced else 3
    else:
      topology_id = "T1"
      pt_bus, cam_bus, radar_bus = 0, 2, 0
      silenced = bool(uds_radar_silenced)
      longitudinal_tier = 2 if silenced else 3

  elif mode == AudiQ3HarnessMode.CAMERA_STOCK_ACC_SMART_SPEED:
    topology_id = "T1"
    pt_bus, cam_bus, radar_bus = 0, 2, 0
    longitudinal_tier = 3
    silenced = False

  elif mode == AudiQ3HarnessMode.RADARLESS_FORCE_OP_LONG:
    topology_id = "T_RADARLESS"
    pt_bus, cam_bus, radar_bus = 0, 2, None
    longitudinal_tier = 1
    silenced = False

  else:
    # Mode 0: Automatic post-relay CAN topology classification
    if bool(s2 & CORE_PT_MARKERS) and not bool(s0 & CORE_PT_MARKERS):
      # T5: Reversed Bus 0 / Bus 2 orientation (gateway PT/Extended CAN on Bus 2, camera on Bus 0)
      topology_id = "T5"
      pt_bus, cam_bus = 2, 0
      if RADAR_PRIMARY_ADDR in s2 or (bool(s2 & RADAR_MARKERS) and not bool((s0 | s1) & RADAR_MARKERS)):
        radar_bus = 2
        silenced = bool(uds_opt_in and uds_radar_silenced)
        longitudinal_tier = 2 if silenced else 3
      elif (RADAR_PRIMARY_ADDR in s1) or bool(s1 & RADAR_MARKERS):
        radar_bus = 1
        longitudinal_tier = 1
        silenced = False
      elif (RADAR_PRIMARY_ADDR in s0) or bool(s0 & RADAR_MARKERS):
        radar_bus = 0
        longitudinal_tier = 1
        silenced = False
      elif uds_radar_silenced:
        radar_bus = None
        longitudinal_tier = 2
        silenced = True
      else:
        radar_bus = None
        longitudinal_tier = 1
        silenced = False

    elif (
      RADAR_PRIMARY_ADDR in s0
      and RADAR_PRIMARY_ADDR in s2
      and bool(s0 & CAMERA_MARKERS)
      and bool(s2 & CAMERA_MARKERS)
      and bus1_has_pt
    ):
      # Pre-relay 6-wire J533 gateway capture (during SAFETY_ELM327 when SBU relay bridges Bus 0 <-> Bus 2)
      topology_id = "T4"
      pt_bus, cam_bus, radar_bus = 0, 2, 2
      longitudinal_tier = 1
      silenced = False

    elif RADAR_PRIMARY_ADDR in s0:
      # T1: Camera-only harness where J428 radar (0x122) shares Bus 0 with gateway/PT
      topology_id = "T1"
      pt_bus, cam_bus, radar_bus = 0, 2, 0
      silenced = bool(uds_opt_in and uds_radar_silenced)
      longitudinal_tier = 2 if silenced else 3

    elif (RADAR_PRIMARY_ADDR in s2) or (0x117 in s2 and 0x117 not in s0):
      # T2 / T4: J428 radar isolated on Bus 2 behind Panda relay
      topology_id = "T4" if bus1_has_pt else "T2"
      pt_bus, cam_bus, radar_bus = 0, 2, 2
      longitudinal_tier = 1
      silenced = False

    elif (RADAR_PRIMARY_ADDR in s1) or (0x117 in s1):
      # T3: Custom dual-tap harness with J428 radar isolated on Bus 1
      topology_id = "T3"
      pt_bus, cam_bus, radar_bus = 0, 2, 1
      longitudinal_tier = 1
      silenced = False

    elif bool(s0 & RADAR_MARKERS):
      # T1: Secondary J428 radar markers still present on Bus 0
      topology_id = "T1"
      pt_bus, cam_bus, radar_bus = 0, 2, 0
      silenced = False
      longitudinal_tier = 3

    elif uds_opt_in and uds_radar_silenced and (bool(s0 & CORE_PT_MARKERS) or bool(s2 & CAMERA_MARKERS)):
      # T1 after UDS 0x757->0x7C1 silenced all radar markers on Bus 0
      topology_id = "T1"
      pt_bus, cam_bus, radar_bus = 0, 2, 0
      longitudinal_tier = 2
      silenced = True

    elif bool(s0 & CORE_PT_MARKERS) or bool(s2 & CAMERA_MARKERS):
      # Live MQB vehicle/camera traffic present with zero radar messages on any bus
      topology_id = "T_RADARLESS"
      pt_bus, cam_bus, radar_bus = 0, 2, None
      longitudinal_tier = 1
      silenced = False

    else:
      # Empty / unpopulated CAN bus snapshot -> safe conservative Tier 3 default
      topology_id = "T1"
      pt_bus, cam_bus, radar_bus = 0, 2, 0
      longitudinal_tier = 3
      silenced = False

  bsm_bus = _resolve_bsm_bus(normalized, pt_bus, cam_bus, radar_bus)
  summary_zh_tw = _build_summary_zh_tw(
    topology_id=topology_id,
    harness_mode=int(mode),
    pt_bus=pt_bus,
    cam_bus=cam_bus,
    radar_bus=radar_bus,
    bsm_bus=bsm_bus,
    longitudinal_tier=longitudinal_tier,
    uds_opt_in=bool(uds_opt_in),
    uds_radar_silenced=silenced,
  )

  return MQBHarnessTopology(
    topology_id=topology_id,
    harness_mode=int(mode),
    pt_bus=pt_bus,
    cam_bus=cam_bus,
    radar_bus=radar_bus,
    bsm_bus=bsm_bus,
    longitudinal_tier=longitudinal_tier,
    uds_radar_silenced=silenced,
    bus_addrs=normalized,
    summary_zh_tw=summary_zh_tw,
  )


def parse_bus_addrs_json(payload: str | bytes | Mapping[Any, Any]) -> dict[int, list[int]]:
  if isinstance(payload, (str, bytes)):
    try:
      decoded = json.loads(payload)
    except json.JSONDecodeError as exc:
      raise ValueError(f"Malformed bus JSON: {exc}") from exc
  elif isinstance(payload, Mapping):
    decoded = payload
  else:
    raise ValueError(f"Unsupported bus JSON payload type: {type(payload).__name__}")

  if not isinstance(decoded, Mapping):
    raise ValueError("Bus JSON root must be a JSON object mapping bus index ('0', '1', '2') to CAN ID lists")

  # Allow full AudiQ3DetectedTopology JSON objects that wrap 'bus_addrs'
  if "bus_addrs" in decoded and isinstance(decoded["bus_addrs"], Mapping) and all(
    k not in VALID_BUS_INDICES and k not in ("0", "1", "2") for k in decoded.keys()
  ):
    decoded = decoded["bus_addrs"]

  return _normalize_bus_addrs(decoded)


def detected_topology_to_dict(
  topology: MQBHarnessTopology,
  *,
  openpilot_longitudinal_enabled: bool | None = None,
) -> dict[str, Any]:
  op_long = topology.openpilot_longitudinal_enabled if openpilot_longitudinal_enabled is None else bool(openpilot_longitudinal_enabled)
  return {
    "topology_id": topology.topology_id,
    "harness_mode": int(topology.harness_mode),
    "pt_bus": int(topology.pt_bus),
    "cam_bus": int(topology.cam_bus),
    "radar_bus": topology.radar_bus,
    "bsm_bus": topology.bsm_bus,
    "longitudinal_tier": int(topology.longitudinal_tier),
    "uds_radar_silenced": bool(topology.uds_radar_silenced),
    "bus_addrs": {str(b): sorted(int(a) for a in topology.bus_addrs.get(b, [])) for b in VALID_BUS_INDICES},
    "openpilot_longitudinal_enabled": op_long,
    "summary_zh_tw": topology.summary_zh_tw,
  }


def serialize_detected_topology(
  topology: MQBHarnessTopology,
  *,
  openpilot_longitudinal_enabled: bool | None = None,
) -> str:
  return json.dumps(
    detected_topology_to_dict(topology, openpilot_longitudinal_enabled=openpilot_longitudinal_enabled),
    ensure_ascii=False,
    sort_keys=False,
  )


to_detected_topology_json = serialize_detected_topology


def deserialize_detected_topology(raw: str | bytes | Mapping[str, Any]) -> MQBHarnessTopology:
  if isinstance(raw, (str, bytes)):
    try:
      data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as exc:
      raise ValueError(f"Malformed AudiQ3DetectedTopology JSON: {exc}") from exc
  elif isinstance(raw, Mapping):
    data = raw
  else:
    raise ValueError(f"Expected JSON string or Mapping, got {type(raw).__name__}")

  if not isinstance(data, Mapping):
    raise ValueError("AudiQ3DetectedTopology JSON must be an object")

  required_keys = ("topology_id", "pt_bus", "cam_bus", "longitudinal_tier")
  missing = [k for k in required_keys if k not in data]
  if missing:
    raise ValueError(f"Missing required keys in AudiQ3DetectedTopology: {missing}")

  topology_id = data["topology_id"]
  if not isinstance(topology_id, str) or topology_id not in VALID_TOPOLOGY_IDS:
    raise ValueError(f"Invalid topology_id in AudiQ3DetectedTopology: {topology_id!r}")

  pt_bus = data["pt_bus"]
  if isinstance(pt_bus, bool) or not isinstance(pt_bus, int) or pt_bus not in (0, 2):
    raise ValueError(f"Invalid pt_bus in AudiQ3DetectedTopology: {pt_bus!r}")

  cam_bus = data["cam_bus"]
  if isinstance(cam_bus, bool) or not isinstance(cam_bus, int) or cam_bus not in (0, 2) or pt_bus == cam_bus:
    raise ValueError(f"Invalid cam_bus in AudiQ3DetectedTopology: {cam_bus!r} (pt_bus={pt_bus!r})")

  longitudinal_tier = data["longitudinal_tier"]
  if isinstance(longitudinal_tier, bool) or not isinstance(longitudinal_tier, int) or longitudinal_tier not in (1, 2, 3):
    raise ValueError(f"Invalid longitudinal_tier in AudiQ3DetectedTopology: {longitudinal_tier!r}")

  harness_mode = data.get("harness_mode", 0)
  if isinstance(harness_mode, bool) or not isinstance(harness_mode, int) or harness_mode not in range(6):
    raise ValueError(f"Invalid harness_mode in AudiQ3DetectedTopology: {harness_mode!r}")

  radar_bus = data.get("radar_bus", None)
  if radar_bus is not None:
    if isinstance(radar_bus, bool) or not isinstance(radar_bus, int) or radar_bus not in VALID_BUS_INDICES:
      raise ValueError(f"Invalid radar_bus in AudiQ3DetectedTopology: {radar_bus!r}")

  bsm_bus = data.get("bsm_bus", None)
  if bsm_bus is not None:
    if isinstance(bsm_bus, bool) or not isinstance(bsm_bus, int) or bsm_bus not in VALID_BUS_INDICES:
      raise ValueError(f"Invalid bsm_bus in AudiQ3DetectedTopology: {bsm_bus!r}")

  uds_radar_silenced = data.get("uds_radar_silenced", False)
  if not isinstance(uds_radar_silenced, bool):
    raise ValueError(f"Invalid uds_radar_silenced in AudiQ3DetectedTopology: {uds_radar_silenced!r}")

  summary_zh_tw = data.get("summary_zh_tw", "")
  if not isinstance(summary_zh_tw, str):
    raise ValueError(f"Invalid summary_zh_tw in AudiQ3DetectedTopology: {summary_zh_tw!r}")

  if "openpilot_longitudinal_enabled" in data and not isinstance(data["openpilot_longitudinal_enabled"], bool):
    raise ValueError(f"Invalid openpilot_longitudinal_enabled in AudiQ3DetectedTopology: {data['openpilot_longitudinal_enabled']!r}")

  bus_addrs = _normalize_bus_addrs(data.get("bus_addrs", {}))

  return MQBHarnessTopology(
    topology_id=topology_id,
    harness_mode=harness_mode,
    pt_bus=pt_bus,
    cam_bus=cam_bus,
    radar_bus=radar_bus,
    bsm_bus=bsm_bus,
    longitudinal_tier=longitudinal_tier,
    uds_radar_silenced=uds_radar_silenced,
    bus_addrs=bus_addrs,
    summary_zh_tw=summary_zh_tw,
  )
