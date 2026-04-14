"""
combat_detector.py - 战斗/污染状态检测模块（独立模块）

职责:
  - 监测上传图片的上半部分区域是否存在 #FF3FA1 颜色的长条（战斗/污染指示条）
  - 状态机管理: 正常 -> 遭遇污染(持续显示) -> 恍复(计数+1)
  - 提供污染累计计数供前端展示

检测目标颜色: #FF3FA1 (RGB)
  - R=255, G=63, B=161
  - OpenCV BGR: B=161, G=63, R=255

使用方式:
  from backend.combat_detector import CombatDetector
  detector = CombatDetector()
  result = detector.detect(frame_bgr)   # 返回 {'in_combat': bool, 'count': int}
"""

import cv2
import time
import numpy as np


# 目标颜色 #FF3FA1 的 BGR 值
TARGET_COLOR_BGR = (161, 63, 255)  # (B, G, R)

# 颜色容差（各通道允许的偏差）
COLOR_TOLERANCE = 40

# 检测区域: 图片上半部分的占比（0.0~1.0，默认取上半部 50%）
DETECT_REGION_RATIO = 0.5

# 判定为"存在污染条"的最小像素占比阈值（占检测区域总像素的比例）
MIN_PIXEL_RATIO_THRESHOLD = 0.003

# 连续 N 帧未检测到污染条后才判定为"脱离战斗"（防抖，避免闪烁）
EXIT_COMBAT_FRAMES = 5

# 连续 N 帧检测到污染条后才判定为"进入战斗"（防抖）
ENTER_COMBAT_FRAMES = 2

# 污染解除后的冷却时间（秒），期间忽略新遭遇
COOLDOWN_SECONDS = 2.0


class CombatDetector:
    """
    战斗/污染状态检测器。

    状态机:
      normal ──(连续 ENTER_COMBAT_FRAMES 帧检测到)──> in_combat
      in_combat ──(连续 EXIT_COMBAT_FRAMES 帧未检测到)──> normal (+count+1)

    API:
      detect(frame_bgr) -> dict{'in_combat': bool, 'count': int, 'just_exited': bool}
      reset()           -> 重置计数器和状态
    """

    def __init__(self,
                 target_color=None,
                 color_tolerance=COLOR_TOLERANCE,
                 detect_region_ratio=DETECT_REGION_RATIO,
                 min_pixel_ratio=MIN_PIXEL_RATIO_THRESHOLD,
                 enter_frames=ENTER_COMBAT_FRAMES,
                 exit_frames=EXIT_COMBAT_FRAMES):
        """
        Args:
            target_color: 目标 BGR 颜色元组，默认 #FF3FA1
            color_tolerance: 各通道颜色容差
            detect_region_ratio: 检测区域占图片高度的比例（从顶部开始）
            min_pixel_ratio: 最小像素占比阈值
            enter_frames: 进入战斗所需连续帧数
            exit_frames: 退出战斗所需连续帧数
        """
        self.target_color = np.array(target_color or TARGET_COLOR_BGR, dtype=np.int16)
        self.color_tolerance = color_tolerance
        self.detect_region_ratio = detect_region_ratio
        self.min_pixel_ratio = min_pixel_ratio
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames

        # 状态机内部变量
        self._in_combat = False          # 当前是否处于战斗状态
        self._contamination_count = 0     # 累计污染次数
        self._consecutive_detect = 0      # 连续检测到污染条的帧数
        self._consecutive_miss = 0        # 连续未检测到的帧数
        self._just_exited = False         # 本帧是否刚退出战斗（用于触发一次性事件）
        self._cooldown_until = 0.0        # CD 结束时间（time.time()）

    def _check_color_bar(self, frame_bgr):
        """
        在图片上半部分区域检测是否存在目标颜色的像素聚集（长条）。
        
        Returns:
            bool: 是否检测到污染条
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return False

        # 必须是有效的 BGR 彩色图（3通道）
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return False

        h, w = frame_bgr.shape[:2]

        # 防御：宽或高过小则跳过（避免后续索引越界）
        if w < 2 or h < 2:
            return False

        # 裁剪上半部分检测区域
        detect_h = max(1, int(h * self.detect_region_ratio))
        roi = frame_bgr[0:detect_h, :]

        # 计算各通道与目标颜色的绝对差值
        roi_int = roi.astype(np.int16)
        diff = np.abs(roi_int - self.target_color)

        # 三个通道都在容差范围内 → 匹配像素
        mask = (diff[:, :, 0] <= self.color_tolerance) & \
               (diff[:, :, 1] <= self.color_tolerance) & \
               (diff[:, :, 2] <= self.color_tolerance)

        matched_pixels = np.count_nonzero(mask)
        total_pixels = detect_h * w
        ratio = matched_pixels / total_pixels if total_pixels > 0 else 0

        return ratio >= self.min_pixel_ratio

    def detect(self, frame_bgr):
        """
        检测当前帧的战斗/污染状态。

        Args:
            frame_bgr: 当前帧的 BGR 图片（numpy ndarray）

        Returns:
            dict {
                'in_combat': bool,       # 当前是否在战斗中
                'count': int,            # 累计污染次数
                'just_exited': bool,     # 本帧是否刚退出（一次性标志）
            }
        """
        self._just_exited = False
        detected = self._check_color_bar(frame_bgr)
        now = time.time()

        if detected:
            # CD 期间忽略新遭遇
            if now < self._cooldown_until:
                return {
                    'in_combat': False,
                    'count': self._contamination_count,
                    'just_exited': False,
                }
            self._consecutive_detect += 1
            self._consecutive_miss = 0

            if not self._in_combat and self._consecutive_detect >= self.enter_frames:
                # 进入战斗状态
                self._in_combat = True
                self._consecutive_miss = 0
                print(f"[战斗检测] ⚠️ 遭遇污染！ (连续{self._consecutive_detect}帧确认)")
        else:
            self._consecutive_miss += 1
            self._consecutive_detect = 0

            if self._in_combat and self._consecutive_miss >= self.exit_frames:
                # 退出战斗状态，计数 +1，进入 CD
                self._in_combat = False
                self._consecutive_detect = 0
                self._consecutive_miss = 0
                self._contamination_count += 1
                self._just_exited = True
                self._cooldown_until = now + COOLDOWN_SECONDS
                print(f"[战斗检测] ✅ 污染解除 | 本次污染计数: {self._contamination_count} | CD {COOLDOWN_SECONDS}s")

        return {
            'in_combat': self._in_combat,
            'count': self._contamination_count,
            'just_exited': self._just_exited,
        }

    @property
    def count(self):
        """获取当前累计污染次数"""
        return self._contamination_count

    @property
    def in_combat(self):
        """获取当前是否处于战斗状态"""
        return self._in_combat

    def reset(self):
        """重置所有状态和计数"""
        self._in_combat = False
        self._contamination_count = 0
        self._consecutive_detect = 0
        self._consecutive_miss = 0
        self._just_exited = False
        self._cooldown_until = 0.0
        print("[战斗检测] 状态已重置")
