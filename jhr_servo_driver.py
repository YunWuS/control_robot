import serial


class JHRServoController:
    """
    JHR bus servo driver.
    Protocol frame:
      FF FF | ID | Length | Instruction | Params... | Checksum
    Checksum:
      ~(ID + Length + Instruction + Params...) & 0xFF
    """

    INST_PING = 0x01
    INST_READ = 0x02
    INST_WRITE = 0x03
    INST_REG_WRITE = 0x04
    INST_ACTION = 0x05
    INST_RECOVERY = 0x06
    INST_RESET = 0x0A
    INST_SYNC_READ = 0x82
    INST_SYNC_WRITE = 0x83

    BROADCAST_ID = 0xFE

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        self.ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        print(f"串口已打开: {port} @ {baudrate} bps")

    @staticmethod
    def _u16_le(value: int) -> list[int]:
        value = int(value) & 0xFFFF
        return [value & 0xFF, (value >> 8) & 0xFF]

    @staticmethod
    def _checksum(body: list[int]) -> int:
        return (~sum(body) & 0xFF)

    def _build_packet(self, servo_id: int, instruction: int, params: list[int] | None = None) -> bytes:
        if params is None:
            params = []
        length = len(params) + 2
        body = [servo_id & 0xFF, length & 0xFF, instruction & 0xFF, *[p & 0xFF for p in params]]
        return bytes([0xFF, 0xFF, *body, self._checksum(body)])

    def send_instruction(self, servo_id: int, instruction: int, params: list[int] | None = None) -> None:
        self.ser.write(self._build_packet(servo_id, instruction, params))

    def ping(self, servo_id: int) -> None:
        self.send_instruction(servo_id, self.INST_PING, [])

    def read_data(self, servo_id: int, start_addr: int, data_len: int) -> None:
        # READ params: start_addr, data_len
        self.send_instruction(servo_id, self.INST_READ, [start_addr, data_len])

    def write_data(self, servo_id: int, start_addr: int, data: list[int]) -> None:
        # WRITE params: start_addr, data...
        self.send_instruction(servo_id, self.INST_WRITE, [start_addr, *data])

    def action(self) -> None:
        self.send_instruction(self.BROADCAST_ID, self.INST_ACTION, [])

    def sync_write(self, start_addr: int, data_len_per_servo: int, items: list[tuple[int, list[int]]]) -> None:
        """
        SYNC WRITE params:
          start_addr, data_len_per_servo,
          [id1, data1...], [id2, data2...], ...
        Length in frame:
          (L + 1) * N + 4  where L=data_len_per_servo, N=len(items)
        """
        params = [start_addr & 0xFF, data_len_per_servo & 0xFF]
        for servo_id, data in items:
            if len(data) != data_len_per_servo:
                raise ValueError(
                    f"Servo {servo_id} data length mismatch: "
                    f"expect {data_len_per_servo}, got {len(data)}"
                )
            params.append(servo_id & 0xFF)
            params.extend([d & 0xFF for d in data])
        self.send_instruction(self.BROADCAST_ID, self.INST_SYNC_WRITE, params)

    def set_servos(self, positions: list[float], servo_config: list[dict]) -> None:
        """
        Write all servos in one SYNC WRITE:
          start_addr=0x2A, L=6 (position2 + time2 + speed2)
        """
        items: list[tuple[int, list[int]]] = []
        for i, pos in enumerate(positions):
            cfg = servo_config[i]
            lo = min(cfg["min"], cfg["max"])
            hi = max(cfg["min"], cfg["max"])
            p = max(lo, min(hi, int(pos)))

            # position, time, speed are all little-endian u16 per manual examples
            # time=0 (immediate), speed=500
            data = [
                *self._u16_le(p),
                *self._u16_le(0),
                *self._u16_le(500),
            ]
            items.append((i + 1, data))

        self.sync_write(start_addr=0x2A, data_len_per_servo=6, items=items)

    def close(self):
        self.ser.close()
        print("串口已关闭")
