"""Read-only report of the inputs used during vehicle identification."""
from datetime import UTC, datetime

from opendbc.car.volkswagen.values import CAR, VolkswagenFlags

# Baseline opendbc 5cb4ca3, Volkswagen MQB gateway identification, on the first panda.
MQB_GATEWAY_IDS = (0x40, 0x86, 0xB2, 0xFD)


class StartupDiagnostics:
  KEY = "AudiQ3StartupDiagnostics"

  def __init__(self, params, logger):
    self.params = params
    self.logger = logger
    self.report = {"started": datetime.now(UTC).isoformat(timespec="seconds")}

  def save(self, phase):
    self.report["phase"] = phase
    try:
      self.params.put(self.KEY, self.report, block=True)
    except Exception:
      self.logger.exception("Failed to save Q3 startup diagnostics")

  def observe_fingerprint(self, fingerprint):
    # These are unique received IDs from the exact sample used by get_params.
    buses = {bus: ids for bus, ids in sorted(fingerprint.items()) if 0 <= bus < 128 and ids}
    self.report["bus_ids"] = {str(bus): len(ids) for bus, ids in buses.items()}
    self.report["radar"] = [bus for bus, ids in buses.items() if 0x122 in ids]
    self.report["bsm"] = [bus for bus, ids in buses.items() if 0x30F in ids]
    self.report["can1_gateway_ids"] = [f"0x{addr:02X}" for addr in MQB_GATEWAY_IDS if addr in buses.get(1, {})]

  def interface_selected(self, cp):
    self.report.update(vehicle=cp.carFingerprint, source=str(cp.fingerprintSource), firmware_count=len(cp.carFw),
                       interface_dashcam=cp.dashcamOnly, unknown=cp.brand == "mock",
                       input_safety=[f"{s.safetyModel}/0x{s.safetyParam:X}" for s in cp.safetyConfigs])
    if cp.carFingerprint == CAR.AUDI_Q3_MK2:
      self.report["network"] = str(cp.networkLocation)
      self.report["routing_flags"] = [flag.name for flag in (VolkswagenFlags.RADAR_ISOLATED, VolkswagenFlags.RADAR_BUS1,
                                      VolkswagenFlags.BUS_SWAP, VolkswagenFlags.RADARLESS, VolkswagenFlags.UDS_RADAR_DISABLE)
                                      if cp.flags & flag]

  def finish(self, cp, firmware_limited, master_enabled, has_controller):
    self.report.update(firmware_limited=firmware_limited, master=master_enabled, controller=has_controller, passive=cp.passive,
                       missing_key=cp.secOcRequired and not cp.secOcKeyAvailable, safety=[str(s.safetyModel) for s in cp.safetyConfigs])
    self.save("complete")
