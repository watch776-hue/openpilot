from opendbc.car.carlog import carlog
from opendbc.car.isotp_parallel_query import IsoTpParallelQuery

EXT_DIAG_REQUEST = b'\x10\x03'
EXT_DIAG_RESPONSE = b'\x50\x03'

COM_CONT_RESPONSE = b''


class _ComContIsoTpQuery(IsoTpParallelQuery):
  def __init__(self, *args, req_sid: int = 0x28, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.req_sid = req_sid
    self.negative_response_received = False

  def _create_isotp_msg(self, tx_addr: int, sub_addr: int | None, rx_addr: int):
    isotp_msg = super()._create_isotp_msg(tx_addr, sub_addr, rx_addr)
    orig_recv = isotp_msg.recv

    def _wrapped_recv():
      dat, rx_in_progress = orig_recv()
      if dat is not None and len(dat) >= 1 and dat[0] == 0x7F:
        nrc = dat[2] if len(dat) > 2 else -1
        if nrc != 0x78 and (len(dat) < 2 or dat[1] == self.req_sid):
          self.negative_response_received = True
      return dat, rx_in_progress

    isotp_msg.recv = _wrapped_recv
    return isotp_msg


def disable_ecu(can_recv, can_send, bus=0, addr=0x7d0, sub_addr=None, com_cont_req=b'\x28\x83\x01',
                timeout=0.1, retry=10, rx_offset=0x8):
  """Silence an ECU by disabling sending and receiving messages using UDS 0x28.
  The ECU will stay silent as long as openpilot keeps sending Tester Present.

  This is used to disable the radar in some cars. Openpilot will emulate the radar.
  WARNING: THIS DISABLES AEB!"""
  carlog.warning(f"ecu disable {hex(addr), sub_addr} ...")
  req_sid = com_cont_req[0] if len(com_cont_req) > 0 else 0x28
  expected_com_cont_resp = bytes([(req_sid + 0x40) & 0xFF]) if len(com_cont_req) > 0 else COM_CONT_RESPONSE
  com_cont_timeout = min(max(float(timeout), 0.0), 0.02)
  pending_timeout = max(float(timeout), 0.05)

  for i in range(retry):
    try:
      query = IsoTpParallelQuery(can_send, can_recv, bus, [(addr, sub_addr)], [EXT_DIAG_REQUEST], [EXT_DIAG_RESPONSE],
                                 response_offset=rx_offset)

      for _, _ in query.get_data(timeout).items():
        carlog.warning("communication control disable tx/rx ...")

        com_query = _ComContIsoTpQuery(
          can_send,
          can_recv,
          bus,
          [(addr, sub_addr)],
          [com_cont_req],
          [expected_com_cont_resp],
          response_offset=rx_offset,
          response_pending_timeout=pending_timeout,
          req_sid=req_sid,
        )
        com_query.get_data(com_cont_timeout)
        if com_query.negative_response_received:
          carlog.error("ecu communication control negative response")
          break

        carlog.warning("ecu disabled")
        return True

    except Exception:
      carlog.exception("ecu disable exception")

    carlog.error(f"ecu disable retry ({i + 1}) ...")
  carlog.error("ecu disable failed")
  return False
