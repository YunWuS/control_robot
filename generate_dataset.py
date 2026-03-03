import serial
import random
import time
import numpy as np
import cv2
from pathlib import Path
from servo_constraints_fixed import SERVO_CONFIG, NUM_SERVOS, apply_constraint_group

# ====================== 底层控制器（严格遵循《通讯协议手册》） ======================
class JHRServoController:
    def __init__(self, port: str, baudrate: int = 115200):
        self.ser = serial.Serial(port, baudrate=baudrate, timeout=0.1)
        print(f"串口已打开: {port} @ {baudrate} bps")

    def _checksum(self, packet: list) -> int:
        """协议手册校验和计算方法"""
        return (~sum(packet) & 0xFF)

    def set_servos(self, positions: list):
        """使用 SYNC WRITE 一次性控制全部18个舵机（严格符合协议手册）"""
        N = NUM_SERVOS
        L = 6                                      # 每个舵机数据长度（位置2 + 时间2 + 速度2）

        # 严格按照手册公式计算 Length
        length = (L + 1) * N + 4                   # = 130 (0x82)

        packet = [0xFF, 0xFF, 0xFE, length, 0x83, 0x2A, L]

        for i in range(N):
            pos = int(positions[i])
            cfg = SERVO_CONFIG[i]
            pos = max(cfg['min'], min(cfg['max'], pos))

            packet.extend([
                i + 1,                             # 舵机ID (1~18)
                pos & 0xFF,                        # 位置低字节
                (pos >> 8) & 0xFF,                 # 位置高字节
                0x00, 0x00,                        # 时间 = 0（立即执行）
                0xF4, 0x01                         # 速度 = 500（可改为0xE8 0x03=1000）
            ])

        # 添加校验和（从 ID 开始计算）
        packet.append(self._checksum(packet[2:]))
        self.ser.write(bytes(packet))

    def close(self):
        self.ser.close()
        print("串口已关闭")


# ====================== 主程序 ======================
if __name__ == "__main__":
    controller = JHRServoController(port='COM3')   # ← 请修改为您的实际串口
    cap = cv2.VideoCapture(0)                      # ← 可按需改为其他相机编号

    current_positions = np.array([cfg['default'] for cfg in SERVO_CONFIG], dtype=float)

    dataset_size = 9000
    output_root = Path("dataset")
    images_dir = output_root / "images"
    commands_dir = output_root / "commands"
    images_dir.mkdir(parents=True, exist_ok=True)
    commands_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0

    print("开始生成数据集（图像与18维伺服命令一一对应）...")

    if not cap.isOpened():
        controller.close()
        raise RuntimeError("无法打开摄像头，请检查设备连接或索引。")

    try:
        for i in range(dataset_size):
            group_id = random.randint(0, 6)
            apply_constraint_group(current_positions, group_id)   # 应用约束

            controller.set_servos(current_positions.tolist())
            time.sleep(0.6)                                       # 等待机械稳定（可微调）

            ret, frame = cap.read()
            if not ret:
                print(f"第 {i+1} 次采集失败，跳过该样本。")
                continue

            servo_vector = current_positions.copy()
            saved_count += 1
            sample_name = f"sample_{saved_count:06d}"
            image_path = images_dir / f"{sample_name}.jpg"
            command_path = commands_dir / f"{sample_name}.txt"

            cv2.imwrite(str(image_path), frame)
            np.savetxt(command_path, servo_vector[np.newaxis, :], fmt="%.6f")

            if (i + 1) % 500 == 0:
                print(f"已生成 {i+1}/{dataset_size} 个样本")
    finally:
        cap.release()
        controller.close()

    print(f"数据集构建完成！共保存 {saved_count} 组图像与命令文件")
