import sys
import types

# Allow protocol-unit-test without installing pyserial.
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
        # Avoid opening real serial port, capture outgoing frames only.
        self.ser = _DummySerial()


def _hex(bs: bytes) -> str:
    return " ".join(f"{b:02X}" for b in bs)


def _assert_eq(name: str, actual: bytes, expected_hex: str):
    expected = bytes(int(x, 16) for x in expected_hex.split())
    if actual != expected:
        raise AssertionError(
            f"[{name}] mismatch\n"
            f"  expected: {_hex(expected)}\n"
            f"  actual  : {_hex(actual)}"
        )
    print(f"[PASS] {name}: {_hex(actual)}")


def main():
    c = _TestController()

    # 1) PING example (manual): FF FF 01 02 01 FB
    c.ping(0x01)
    _assert_eq("PING ID=1", c.ser.writes[-1], "FF FF 01 02 01 FB")

    # 2) READ DATA example (manual): FF FF 01 04 02 38 02 BE
    c.read_data(0x01, 0x38, 0x02)
    _assert_eq("READ ID=1 addr=0x38 len=2", c.ser.writes[-1], "FF FF 01 04 02 38 02 BE")

    # 3) WRITE DATA example (manual): FF FF 01 09 03 2A 00 08 00 00 E8 03 D5
    c.write_data(0x01, 0x2A, [0x00, 0x08, 0x00, 0x00, 0xE8, 0x03])
    _assert_eq(
        "WRITE ID=1 pos/time/speed",
        c.ser.writes[-1],
        "FF FF 01 09 03 2A 00 08 00 00 E8 03 D5",
    )

    # 4) ACTION broadcast example (manual): FF FF FE 02 05 FA
    c.action()
    _assert_eq("ACTION broadcast", c.ser.writes[-1], "FF FF FE 02 05 FA")

    # 5) SYNC WRITE example (manual, ID1-ID4)
    # FF FF FE 20 83 2A 06
    # 01 00 08 00 00 E8 03
    # 02 00 08 00 00 E8 03
    # 03 00 08 00 00 E8 03
    # 04 00 08 00 00 E8 03
    # 58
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
    _assert_eq(
        "SYNC_WRITE ID1-4",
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

    print("\nAll protocol packet checks passed.")


if __name__ == "__main__":
    main()
