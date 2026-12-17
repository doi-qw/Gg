"""
cup_tracking_engine.py (v3.0 — привязка к руке, HoughCircles для прозрачной кружки)
Принципы:
1. Кружка ищется ТОЛЬКО в ROI вокруг ладони (±12% кадра) — не по всему кадру.
   Это отсекает другие кружки на столе.
2. Для прозрачной кружки используется HoughCircles по edge map (Canny) —
   прозрачное стекло даёт характерный контур с искажением фона.
3. Привязка к движению руки: если кружка не двигается вместе с ладонью
   (расстояние растёт > порога) — это не та кружка, отбрасываем.
4. Temporal smoothing: позиция кружки сглаживается экспоненциально,
   чтобы не было скачков между кадрами.
5. Fallback: если кружка не найдена — позиция = центр ладони (с пометкой).
"""
import cv2
import numpy as np
from config import (
    CUP_TEMPLATE_W, CUP_SEARCH_MARGIN, CUP_MATCH_THRESHOLD,
    CUP_SCALES, CUP_FALLBACK_TO_PALM, CUP_MIN_AREA_FRAC,
)

# ROI вокруг ладони (доля высоты кадра)
CUP_ROI_HALF = 0.12
# Максимальное расстояние кружка-ладонь (доля высоты кадра)
CUP_MAX_DIST = 0.10
# Экспоненциальное сглаживание позиции
CUP_ALPHA = 0.6
# HoughCircles параметры
HOUGH_DP = 1.2
HOUGH_MIN_DIST_RATIO = 0.3
HOUGH_PARAM1 = 100
HOUGH_PARAM2 = 30
HOUGH_MINR_RATIO = 0.04
HOUGH_MAXR_RATIO = 0.12


class CupTrackingEngine:
    def __init__(self):
        self.smooth_cx = None
        self.smooth_cy = None
        self.smooth_r = None
        self.consecutive_fallback = 0

    def _get_palm_center(self, df, side, idx):
        col_x = f'x_9_{side}'
        col_y = f'y_9_{side}'
        if col_x not in df.columns or col_y not in df.columns:
            return None, None
        x = df[col_x].iloc[idx]
        y = df[col_y].iloc[idx]
        if np.isfinite(x) and np.isfinite(y):
            return float(x), float(y)
        return None, None

    def _detect_cup_in_roi(self, rgb, palm_cx, palm_cy, W, H):
        """
        Ищет кружку в ROI вокруг ладони через HoughCircles.
        Возвращает (cx, cy, r) в нормализованных координатах кадра, либо None.
        """
        half = int(CUP_ROI_HALF * H)
        px, py = int(palm_cx * W), int(palm_cy * H)
        x0 = max(0, px - half)
        x1 = min(W, px + half)
        y0 = max(0, py - half)
        y1 = min(H, py + half)

        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        gray = cv2.medianBlur(gray, 5)

        min_r = int(HOUGH_MINR_RATIO * H)
        max_r = int(HOUGH_MAXR_RATIO * H)
        min_dist = int(max_r * HOUGH_MIN_DIST_RATIO)

        try:
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, dp=HOUGH_DP,
                minDist=min_dist, param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
                minRadius=min_r, maxRadius=max_r
            )
        except cv2.error:
            return None

        if circles is None or len(circles) == 0:
            return None

        # Берём ближайший к центру ладони круг
        best = None
        best_d = float('inf')
        for c in circles[0]:
            cx_roi, cy_roi, r = c
            # центр ROI в координатах кадра
            cx_full = (x0 + cx_roi) / W
            cy_full = (y0 + cy_roi) / H
            d = np.hypot(cx_full - palm_cx, cy_full - palm_cy)
            if d < best_d:
                best_d = d
                best = (cx_full, cy_full, r / max(W, H))

        if best is None or best_d > CUP_MAX_DIST:
            return None

        return best

    def _init_from_hand(self, df, side):
        """
        Находит кадр, где рука схватила кружку: ладонь видна, но рука поднята
        (y < 0.5) и скорость мала. Это момент, когда кружка в руке.
        Возвращает (frame_idx, cx, cy, r) или None.
        """
        if f'y_9_{side}' not in df.columns:
            return None
        y = df[f'y_9_{side}'].values
        x = df[f'x_9_{side}'].values
        meas = df[f'meas_{side}'].values.astype(bool) if f'meas_{side}' in df.columns else np.ones(len(df), dtype=bool)

        # Ищем первые кадры где ладонь поднята (y < 0.5) и рука валидна
        candidates = np.where(meas & np.isfinite(y) & (y < 0.5))[0]
        if len(candidates) < 5:
            return None
        # Берём первый такой кадр
        idx = int(candidates[0])
        return idx, float(x[idx]), float(y[idx]), 0.07

    def track(self, video_path, df, side=1):
        """
        Проходит по видео, ищет кружку в ROI вокруг ладони,
        обновляет df с колонками cup_cx_{side}, cup_cy_{side}, cup_r_{side}.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return df

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W == 0 or H == 0:
            cap.release()
            return df

        df[f'cup_cx_{side}'] = np.nan
        df[f'cup_cy_{side}'] = np.nan
        df[f'cup_r_{side}'] = np.nan
        df[f'cup_source_{side}'] = 0  # 0=none, 1=hough, 2=palm_fallback

        T = len(df)
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame_idx >= T:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                px, py = self._get_palm_center(df, side, frame_idx)

                cx, cy, r = None, None, None
                src = 0

                if px is not None and py is not None:
                    detected = self._detect_cup_in_roi(rgb, px, py, W, H)
                    if detected is not None:
                        cx, cy, r = detected
                        src = 1

                # Fallback на центр ладони
                if cx is None and CUP_FALLBACK_TO_PALM and px is not None:
                    cx, cy = px, py
                    r = self.smooth_r if self.smooth_r is not None else 0.07
                    src = 2
                    self.consecutive_fallback += 1
                else:
                    self.consecutive_fallback = 0

                # Temporal smoothing
                if cx is not None and cy is not None:
                    if self.smooth_cx is None:
                        self.smooth_cx, self.smooth_cy, self.smooth_r = cx, cy, r
                    else:
                        self.smooth_cx = CUP_ALPHA * cx + (1 - CUP_ALPHA) * self.smooth_cx
                        self.smooth_cy = CUP_ALPHA * cy + (1 - CUP_ALPHA) * self.smooth_cy
                        self.smooth_r = CUP_ALPHA * r + (1 - CUP_ALPHA) * self.smooth_r

                    df.at[frame_idx, f'cup_cx_{side}'] = self.smooth_cx
                    df.at[frame_idx, f'cup_cy_{side}'] = self.smooth_cy
                    df.at[frame_idx, f'cup_r_{side}'] = self.smooth_r
                    df.at[frame_idx, f'cup_source_{side}'] = src

                frame_idx += 1
        finally:
            cap.release()

        # Статистика
        n_hough = int((df[f'cup_source_{side}'] == 1).sum())
        n_fallback = int((df[f'cup_source_{side}'] == 2).sum())
        print(f"  Кружка (рука {'левая' if side == 0 else 'правая'}): "
              f"Hough={n_hough} кадров, fallback к ладони={n_fallback} кадров")

        return df