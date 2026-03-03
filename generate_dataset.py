import random
import time
import numpy as np
import cv2
from pathlib import Path
from servo_constraints import SERVO_CONFIG, NUM_SERVOS, apply_constraint_group
from jhr_servo_driver import JHRServoController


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

            controller.set_servos(current_positions.tolist(), SERVO_CONFIG)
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
