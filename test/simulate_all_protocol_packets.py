import sys
import types

# Make this script runnable even when pyserial is not installed.
if "serial" not in sys.modules:
    serial_stub = types.ModuleType("serial")

    class _SerialStub:
        def __init__(self, *args, **kwargs):
            pass

        def write(self, data):
            pass

        def close(self):
            pass

    serial_stub.Serial = _SerialStub
    sys.modules["serial"] = serial_stub

from jhr_servo_driver import JHRServoController


class _DummySerial:
    def __init__(self):
        self.writes = []

    def write(self, data: bytes):
        self.writes.append(bytes(data))

    def close(self):
        pass


class _TestController(JHRServoController):
    def __init__(self):
        self.ser = _DummySerial()


def _hex(bs: bytes) -> str:
    return " ".join(f"{b:02X}" for b in bs)


def _print_packet(name: str, pkt: bytes, expected_hex: str | None = None):
    actual_hex = _hex(pkt)
    print(f"{name:<12} {actual_hex}")
    if expected_hex is not None:
        ok = actual_hex.upper() == expected_hex.upper()
        print(f"  expected   {expected_hex}")
        print(f"  match      {'YES' if ok else 'NO'}")


def main():
    c = _TestController()

    print("=== Simulate All Instructions (Manual Protocol) ===\n")

    # 1) PING (0x01)
    c.ping(0x01)
    _print_packet("PING", c.ser.writes[-1], "FF FF 01 02 01 FB")

    # 2) READ DATA (0x02): read 2 bytes from 0x38
    c.read_data(0x01, 0x38, 0x02)
    _print_packet("READ", c.ser.writes[-1], "FF FF 01 04 02 38 02 BE")

    # 3) WRITE DATA (0x03): write pos/time/speed from 0x2A
    c.write_data(0x01, 0x2A, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03])
    _print_packet("WRITE", c.ser.writes[-1], "FF FF 01 09 03 2A 00 08 00 00 E8 03 D5")

    # 4) REG WRITE (0x04)
    c.send_instruction(0x01, c.INST_REG_WRITE, [0x2A, 0x00, 0x08, 0x00, 0x00, 0xE8, 0x03])
    _print_packet("REG_WRITE", c.ser.writes[-1], "FF FF 01 09 04 2A 00 08 00 00 E8 03 D4")

    # 5) ACTION (0x05), broadcast
    c.action()
    _print_packet("ACTION", c.ser.writes[-1], "FF FF FE 02 05 FA")

    # 6) SYNC WRITE (0x83), broadcast
    c.sync_write(
        start_addr=0x2A,
        data_len_per_servo=0x06,
        items=[
            (0x01, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03]),
            (0x02, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03]),
            (0x03, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03]),
            (0x04, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03]),
        ],
    )
    _print_packet(
        "SYNC_WRITE",
        c.ser.writes[-1],
        (
            "FF FF FE 20 83 2A 06 "
            "01 00 08 00 00 E8 03 "
            "02 00 08 00 00 E8 03 "
            "03 00 08 00 00 E8 03 "
            "04 00 08 00 00 E8 03 "
            "58"
        ),
    )

    # 7) SYNC READ (0x82), broadcast: read 8 bytes from 0x38 for ID1,ID2
    c.send_instruction(0xFE, c.INST_SYNC_READ, [0x38, 0x08, 0x01, 0x02])
    _print_packet("SYNC_READ", c.ser.writes[-1], "FF FF FE 06 82 38 08 01 02 36")

    # 8) RECOVERY (0x06)
    c.send_instruction(0x01, c.INST_RECOVERY, [])
    _print_packet("RECOVERY", c.ser.writes[-1], "FF FF 01 02 06 F6")

    # 9) RESET (0x0A)
    c.send_instruction(0x01, c.INST_RESET, [])
    _print_packet("RESET", c.ser.writes[-1], None)
    print("  note       RESET sample in OCR text is noisy; packet here follows checksum formula.")

    print("\nDone.")


if __name__ == "__main__":
    main()
