from datetime import datetime
from html import escape

from openpilot.system.ui.lib.multilang import tr


def format_startup_report(report):
  data = report if isinstance(report, dict) else {}
  result = {"badge_text": tr("Pending"), "headline": tr("No startup report yet"), "bus_map_line": "",
            "flags_line": "", "summary_text": tr("This report is saved when the car starts. You can read it again after parking.")}
  if not data:
    return result

  def names(key):
    values = data.get(key)
    return [str(v) for v in values if type(v) in (int, str)] if isinstance(values, list) else []

  def bus_list(key):
    if not isinstance(data.get(key), list):
      return tr("No sample")
    return ", ".join(f"CAN {bus}" for bus in names(key)) or tr("Not seen")

  try:
    stamp = datetime.fromisoformat(data["started"]).astimezone().strftime("%Y-%m-%d %H:%M:%S")
  except (KeyError, TypeError, ValueError, OverflowError, OSError):
    stamp = "?"
  result["bus_map_line"] = f"{tr('Last startup')}  {stamp}"
  phase = data.get("phase")
  if phase != "complete":
    result["headline"] = {"waiting_can": tr("Waiting for the first CAN message"), "identifying": tr("Identifying vehicle")}.get(
      phase if isinstance(phase, str) else "", tr("Startup report unreadable"))
    result["summary_text"] = tr("No vehicle decision was recorded at this stage.")
    return result

  passive = data.get("passive")
  if not isinstance(passive, bool):
    result["headline"] = tr("Startup report unreadable")
    return result
  result["badge_text"] = "Dashcam Mode" if passive or data.get("missing_key") else tr("Control available")
  result["headline"] = f"{tr('Vehicle')}  {data.get('vehicle', '?')}"
  result["flags_line"] = f"{tr('Main switch at startup')}  {tr('On') if data.get('master') else tr('Off')}"
  reasons = []
  if data.get("unknown"):
    reasons.append(tr("Vehicle identification found no matching model."))
  if data.get("master") is False:
    reasons.append(tr("The openpilot main switch was off at startup."))
  if data.get("controller") is False:
    reasons.append(tr("The vehicle interface has no controller."))
  if data.get("firmware_limited"):
    reasons.append(tr("Q3 routing or safety settings failed the firmware check."))
    flags = names("routing_flags")
    if "BUS_SWAP" in flags:
      reasons.append(tr("Powertrain was identified on CAN 2. This firmware expects CAN 0."))
    if "RADAR_BUS1" in flags:
      reasons.append(tr("Radar was identified on CAN 1. This firmware expects CAN 2."))
    elif "RADAR_ISOLATED" not in flags or data.get("network") != "gateway":
      reasons.append(tr("Startup could not confirm the isolated radar route on CAN 2."))
    if "RADARLESS" in flags or "UDS_RADAR_DISABLE" in flags:
      reasons.append(tr("The selected radar mode is unsupported by this firmware."))
  if data.get("interface_dashcam") and not data.get("unknown"):
    reasons.append(tr("The vehicle interface selected recording only."))
  if data.get("missing_key"):
    reasons.append(tr("Vehicle security key unavailable."))
  if not reasons:
    reasons.append(tr("Recording only was selected.") if passive else tr("Startup checks passed. Engagement is a separate status."))

  rows = list(reasons)
  counts = data.get("bus_ids")
  counts_text = " / ".join(f"CAN {b} = {n}" for b, n in counts.items() if str(b).isdigit() and type(n) is int) if isinstance(counts, dict) else ""
  rows.append(f"{tr('CAN IDs at identification')}  {counts_text or (tr('Not seen') if counts == {} else tr('No sample'))}")
  if data.get("vehicle") == "AUDI_Q3_MK2":
    gateway_ids = data.get("can1_gateway_ids")
    if isinstance(gateway_ids, list):
      gateway_text = ", ".join(names("can1_gateway_ids")) or tr("Not seen")
    else:
      gateway_text = tr("No sample")
    rows.append(f"{tr('MQB gateway IDs on CAN 1')}  {gateway_text}")
  rows.append(f"{tr('Radar')} 0x122  {bus_list('radar')}     |     BSM 0x30F  {bus_list('bsm')}")
  rows.append(f"{tr('Safety configuration')}  {', '.join(names('input_safety')) or '?'}  →  {', '.join(names('safety')) or '?'}")
  rows.append(f"{tr('Identification source')}  {data.get('source', '?')}     |     {tr('Firmware entries')}  {data.get('firmware_count', '?')}")
  result["summary_text"] = "".join(f"<p>{escape(row)}</p>" for row in rows)
  return result
