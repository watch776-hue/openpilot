"""Post-relay CAN topology probe for the 2024 Audi Q3 (AUDI_Q3_MK2, MQB) custom harness.

During fingerprinting the panda relay is still closed (ELM327 safety), so the camera bus is not
separated from the powertrain bus and Bus 1 may be empty. Once card has initialized the car
interface (``ControlsReady`` -> pandad switches to the car safety mode and opens the relay),
this probe accumulates the CAN addresses seen per physical bus for a short window and runs the
opendbc ``classify_mqb_harness`` engine on the *post-relay* view. The result is persisted to the
``AudiQ3DetectedTopology`` param (PROJECT.md §2 JSON schema) for the UI / CLI diagnostics.
"""
from __future__ import annotations

import json
from typing import Any

from openpilot.common.swaglog import cloudlog

AUDI_Q3_FINGERPRINT = "AUDI_Q3_MK2"
# 100Hz card loop -> 3 seconds of post-relay CAN traffic, enough to see 5Hz/10Hz messages (Kombi_03, SWA_01) several times
DEFAULT_PROBE_FRAMES = 300
PHYSICAL_BUSES = (0, 1, 2)


def _read_int(params: Any, key: str, default: int, valid: range) -> int:
  try:
    val = params.get(key, return_default=True)
    val = int(val) if val is not None and str(val).strip() != "" else default
  except (TypeError, ValueError):
    return default
  return val if val in valid else default


def _read_bool(params: Any, key: str, default: bool) -> bool:
  try:
    val = params.get(key, return_default=True)
  except Exception:
    return default
  if val is None:
    return default
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes", "on")


class AudiQ3TopologyProbe:
  """Accumulates post-relay CAN bus addresses and persists the classified harness topology."""

  def __init__(self, CP: Any, params: Any, probe_frames: int = DEFAULT_PROBE_FRAMES) -> None:
    self.CP = CP
    self.params = params
    self.probe_frames = max(1, int(probe_frames))
    self.active = CP.carFingerprint == AUDI_Q3_FINGERPRINT and not CP.passive
    self.frames = 0
    self.done = not self.active
    self.result: dict[str, Any] | None = None
    self.bus_addrs: dict[int, set[int]] = {b: set() for b in PHYSICAL_BUSES}
    # multi-panda setups put the car on the last panda (see opendbc CanBus offset)
    self.bus_offset = 4 * max(len(CP.safetyConfigs) - 1, 0)

  def feed(self, can_list) -> dict[str, Any] | None:
    """Feed one card cycle worth of CAN packets ([(nanos, [(addr, dat, src), ...]), ...]).

    Returns the persisted topology dict once the probe window completes, otherwise None.
    """
    if self.done:
      return None

    for entry in can_list:
      frames = entry[1] if len(entry) >= 2 else ()
      for addr, _, src in frames:
        bus = int(src) - self.bus_offset
        if bus in self.bus_addrs:  # ignore TX echoes (src >= 128) and other pandas
          self.bus_addrs[bus].add(int(addr))

    self.frames += 1
    if self.frames < self.probe_frames:
      return None

    self.done = True
    try:
      self.result = self.classify_and_persist()
    except Exception:
      cloudlog.exception("audi_q3_topology_probe: classification failed")
      self.result = None
    return self.result

  def classify_and_persist(self) -> dict[str, Any]:
    from opendbc.car.volkswagen.harness import classify_mqb_harness
    from opendbc.car.volkswagen.values import VolkswagenFlags

    harness_mode = _read_int(self.params, "AudiQ3HarnessMode", 0, range(6))
    uds_opt_in = _read_bool(self.params, "AudiQ3UdsRadarDisableOptIn", False)
    # Tier 2 is only reached after CarInterface.init() confirmed 0x122 cessation and upgraded CP in place
    uds_radar_silenced = bool(self.CP.flags & VolkswagenFlags.UDS_RADAR_DISABLE)

    bus_addrs = {b: sorted(addrs) for b, addrs in self.bus_addrs.items()}
    topo = classify_mqb_harness(bus_addrs, harness_mode=harness_mode, uds_opt_in=uds_opt_in,
                                uds_radar_silenced=uds_radar_silenced)
    topo_dict = topo.to_detected_topology_dict(openpilot_longitudinal_enabled=bool(self.CP.openpilotLongitudinalControl))

    topo_json = json.dumps(topo_dict, ensure_ascii=False)
    try:
      self.params.put("AudiQ3DetectedTopology", topo_json, block=True)
    except TypeError:
      # tolerate a JSON-typed registration of the key
      self.params.put("AudiQ3DetectedTopology", topo_dict, block=True)

    cp_tier = 3 if not self.CP.openpilotLongitudinalControl else (2 if uds_radar_silenced else 1)
    if (topo.longitudinal_tier == 3) != (cp_tier == 3):
      # the fingerprint-time (pre-relay) classification disagrees with the live bus view; the safety
      # mode is already latched for this drive, so only report it. It takes effect on the next ignition.
      cloudlog.warning(
        f"audi_q3_topology_probe: post-relay topology {topo.topology_id} (tier {topo.longitudinal_tier}) "
        + f"differs from active CarParams tier {cp_tier}"
      )
    cloudlog.info(f"audi_q3_topology_probe: detected {topo.topology_id} tier {topo.longitudinal_tier}")
    return topo_dict
