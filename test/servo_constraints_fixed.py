# import random
# import numpy as np

# # ====================== 您的18个舵机配置（来自您上传的表格，ID=1..18） ======================
# # 约定：SERVO_CONFIG[i] 对应表格里的 ID=i+1
# # 注意：部分舵机方向相反（min > max），例如：
# #   - ID16 眼球上下：2248(上) -> 1848(下)
# #   - ID18 眉毛右1：2248(上) -> 1848(下)
# SERVO_CONFIG = [
#     {'id': 1,  'min': 1748, 'max': 2348, 'default': 2048, 'name': '头上下'},
#     {'id': 2,  'min': 500,  'max': 3648, 'default': 2048, 'name': '头左右'},
#     {'id': 3,  'min': 1648, 'max': 2448, 'default': 2048, 'name': '摆头'},

#     {'id': 4,  'min': 2048, 'max': 2448, 'default': 2048, 'name': '微笑左'},
#     {'id': 5,  'min': 2048, 'max': 2348, 'default': 2048, 'name': '下嘴唇左'},
#     {'id': 6,  'min': 1648, 'max': 2048, 'default': 2048, 'name': '微笑右'},
#     {'id': 7,  'min': 1748, 'max': 2048, 'default': 2048, 'name': '下嘴唇右'},

#     {'id': 8,  'min': 1748, 'max': 2348, 'default': 2048, 'name': '眼球左右'},

#     {'id': 9,  'min': 1800, 'max': 2300, 'default': 2048, 'name': '眉毛左2'},
#     {'id': 10, 'min': 1800, 'max': 2300, 'default': 2048, 'name': '眉毛右2'},

#     {'id': 11, 'min': 1800, 'max': 2048, 'default': 2048, 'name': '下巴'},

#     {'id': 12, 'min': 1748, 'max': 2048, 'default': 2048, 'name': '上嘴唇左'},
#     {'id': 13, 'min': 2048, 'max': 2348, 'default': 2048, 'name': '上嘴唇右'},

#     {'id': 14, 'min': 1648, 'max': 2548, 'default': 2048, 'name': '眨眼左'},
#     {'id': 15, 'min': 1548, 'max': 2448, 'default': 2048, 'name': '眨眼右'},

#     # 方向相反：min > max
#     {'id': 16, 'min': 2248, 'max': 1848, 'default': 2048, 'name': '眼球上下'},
#     {'id': 17, 'min': 1848, 'max': 2248, 'default': 2048, 'name': '眉毛左1'},
#     # 方向相反：min > max
#     {'id': 18, 'min': 2248, 'max': 1848, 'default': 2048, 'name': '眉毛右1'},
# ]

# NUM_SERVOS = 18


# def _range_bounds(servo_idx: int):
#     cfg = SERVO_CONFIG[servo_idx]
#     lo = min(cfg['min'], cfg['max'])
#     hi = max(cfg['min'], cfg['max'])
#     return lo, hi


# def clamp(value: float, servo_idx: int) -> int:
#     """将值限制在舵机合法范围内（兼容 min>max 的反向舵机）"""
#     lo, hi = _range_bounds(servo_idx)
#     return int(max(lo, min(hi, round(float(value)))))


# def _interp(cfg: dict, t: float) -> float:
#     """按比例 t∈[0,1] 在 [min,max] 上插值，允许 min>max（反向）"""
#     return cfg['min'] + t * (cfg['max'] - cfg['min'])


# def apply_constraint_group(current_positions: np.ndarray, group_id: int):
#     """
#     应用7组约束（专家策略）
#     current_positions: 18维 numpy 数组，会原地修改
#     group_id: 0~6
#     """
#     if group_id == 0:  # 1) 头部随机移动 (0,1,2)
#         for i in range(3):
#             lo, hi = _range_bounds(i)
#             current_positions[i] = clamp(random.uniform(lo, hi), i)

#     elif group_id == 1:  # 2) 眼球左右 (idx=7)
#         i = 7
#         lo, hi = _range_bounds(i)
#         current_positions[i] = clamp(random.uniform(lo, hi), i)

#     elif group_id == 2:  # 3) 眼球上下 (idx=15, 反向舵机)
#         i = 15
#         lo, hi = _range_bounds(i)
#         current_positions[i] = clamp(random.uniform(lo, hi), i)

#     elif group_id == 3:  # 4) 眨眼同步（左右强制一致）
#         t = random.uniform(0.6, 1.0)
#         left_i, right_i = 13, 14
#         left_raw = _interp(SERVO_CONFIG[left_i], t)
#         right_raw = _interp(SERVO_CONFIG[right_i], t)
#         avg = (left_raw + right_raw) / 2.0
#         current_positions[left_i] = clamp(avg, left_i)
#         current_positions[right_i] = clamp(avg, right_i)

#     elif group_id == 4:  # 5) 眉毛互斥：只允许 brow1 / brow2 / neutral
#         action = random.choice(['brow1', 'brow2', 'neutral'])
#         brow2 = [8, 9]        # 眉毛左2/右2
#         brow1 = [16, 17]      # 眉毛左1/右1（idx=17 反向）

#         if action == 'brow1':
#             t = random.uniform(0.6, 1.0)
#             for i in brow1:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in brow2:
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         elif action == 'brow2':
#             t = random.uniform(0.6, 1.0)
#             for i in brow2:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in brow1:
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         else:  # neutral
#             for i in brow2 + brow1:
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#     elif group_id == 5:  # 6) 嘴巴互斥（只允许一种动作）
#         action = random.choice(['smile', 'lower_lip', 'upper_lip', 'chin', 'neutral'])
#         smile = [3, 5]
#         lower = [4, 6]
#         upper = [11, 12]
#         chin = [10]
#         mouth_all = smile + lower + chin + upper

#         if action == 'smile':
#             t = random.uniform(0.6, 1.0)
#             for i in smile:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in (lower + chin + upper):
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         elif action == 'lower_lip':
#             t = random.uniform(0.6, 1.0)
#             for i in lower:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in (smile + chin + upper):
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         elif action == 'upper_lip':
#             t = random.uniform(0.6, 1.0)
#             for i in upper:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in (smile + lower + chin):
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         elif action == 'chin':
#             t = random.uniform(0.6, 1.0)
#             for i in chin:
#                 current_positions[i] = clamp(_interp(SERVO_CONFIG[i], t), i)
#             for i in (smile + lower + upper):
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#         else:  # neutral
#             for i in mouth_all:
#                 current_positions[i] = SERVO_CONFIG[i]['default']

#     elif group_id == 6:  # 7) 随机轻微嘴巴微调（自然度）
#         mouth_indices = [3, 4, 5, 6, 10, 11, 12]
#         idx = random.choice(mouth_indices)
#         offset = random.uniform(-30, 30)
#         current_positions[idx] = clamp(current_positions[idx] + offset, idx)
