"""
cup_tracking_engine.py — Отслеживание кружки через шаблонное сопоставление (matchTemplate).
Работает как пост-обработчик: принимает видео и DataFrame с координатами руки,
возвращает обновленный DataFrame с колонками cup_cx_{side}, cup_cy_{side}, cup_r_{side}.
Если кружка теряется — fallback на центр ладони (если рука видна).
Все пороги берутся из config.py.
"""
import cv2
import numpy as np
from config import (
    CUP_TEMPLATE_W, CUP_SEARCH_MARGIN, CUP_MATCH_THRESHOLD,
    CUP_SCALES, CUP_FALLBACK_TO_PALM, CUP_MIN_AREA_FRAC,
)


class CupTrackingEngine:
    def __init__(self):
        self.template = None
        self.prev_cx = None
        self.prev_cy = None
        self.prev_r = None
        self._initialized = False

    def _get_palm_center(self, df, side, idx):
        """Центр ладони ≈ точка 9 (основание среднего пальца)."""
        col_x = f'x_9_{side}'
        col_y = f'y_9_{side}'
        if col_x not in df.columns or col_y not in df.columns:
            return None, None
        x = df[col_x].iloc[idx]
        y = df[col_y].iloc[idx]
        if np.isfinite(x) and np.isfinite(y):
            return float(x), float(y)
        return None, None

    def _init_template(self, rgb, cx, cy, W, H):
        """Инициализирует шаблон кружки из первого кадра, где видна рука."""
        px, py = int(cx * W), int(cy * H)
        half = CUP_TEMPLATE_W // 2
        x0 = max(0, px - half)
        x1 = min(W, px + half)
        y0 = max(0, py - half)
        y1 = min(H, py + half)
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            return
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if gray.shape[0] < 16 or gray.shape[1] < 16:
            return
        self.template = cv2.resize(gray, (CUP_TEMPLATE_W, CUP_TEMPLATE_W))
        self.prev_cx, self.prev_cy = cx, cy
        self.prev_r = CUP_TEMPLATE_W / (2 * max(W, H))
        self._initialized = True

    def _search_cup(self, rgb, W, H, search_cx, search_cy):
        """Ищет кружку в зоне поиска вокруг (search_cx, search_cy)."""
        if self.template is None:
            return None, None, None

        margin_px = int(CUP_SEARCH_MARGIN * max(W, H))
        cx_px = int(search_cx * W)
        cy_px = int(search_cy * H)
        x0 = max(0, cx_px - margin_px)
        x1 = min(W, cx_px + margin_px)
        y0 = max(0, cy_px - margin_px)
        y1 = min(H, cy_px + margin_px)

        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0:
            return None, None, None
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

        best_score = -1.0
        best_x, best_y, best_scale = 0, 0, 1.0

        for scale in CUP_SCALES:
            tw = int(CUP_TEMPLATE_W * scale)
            th = int(CUP_TEMPLATE_W * scale)
            if tw > gray_roi.shape[1] or th > gray_roi.shape[0]:
                continue
            tmpl_resized = cv2.resize(self.template, (tw, th))
            try:
                res = cv2.matchTemplate(gray_roi, tmpl_resized, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = max_val
                best_x = max_loc[0] + tw // 2
                best_y = max_loc[1] + th // 2
                best_scale = scale

        if best_score < CUP_MATCH_THRESHOLD:
            return None, None, None

        # Пересчитываем в нормализованные координаты всего кадра
        abs_x = (x0 + best_x) / W
        abs_y = (y0 + best_y) / H
        abs_r = (CUP_TEMPLATE_W * best_scale) / (2 * max(W, H))
        return abs_x, abs_y, abs_r

    def track(self, video_path, df, side=1):
        """
        Проходит по видео, ищет кружку, добавляет колонки в df.
        side: 0 (левая) или 1 (правая) — рука, которая взаимодействует с кружкой.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return df

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W == 0 or H == 0:
            cap.release()
            return df

        # Инициализация колонок
        df[f'cup_cx_{side}'] = np.nan
        df[f'cup_cy_{side}'] = np.nan
        df[f'cup_r_{side}'] = np.nan

        T = len(df)
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame_idx >= T:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                px, py = self._get_palm_center(df, side, frame_idx)

                # Инициализация шаблона на первом кадре с видимой рукой
                if not self._initialized and px is not None:
                    self._init_template(rgb, px, py, W, H)

                cx, cy, r = None, None, None

                if self._initialized:
                    # Зона поиска: вокруг предыдущей позиции кружки или руки
                    search_x = self.prev_cx if self.prev_cx is not None else px
                    search_y = self.prev_cy if self.prev_cy is not None else py
                    if search_x is not None and search_y is not None:
                        cx, cy, r = self._search_cup(rgb, W, H, search_x, search_y)

                # Fallback на центр ладони, если кружка не найдена
                if cx is None and CUP_FALLBACK_TO_PALM and px is not None:
                    cx, cy = px, py
                    r = self.prev_r if self.prev_r is not None else CUP_TEMPLATE_W / (2 * max(W, H))

                # Обновляем состояние
                if cx is not None and cy is not None:
                    self.prev_cx, self.prev_cy, self.prev_r = cx, cy, r
                    df.at[frame_idx, f'cup_cx_{side}'] = cx
                    df.at[frame_idx, f'cup_cy_{side}'] = cy
                    df.at[frame_idx, f'cup_r_{side}'] = r

                frame_idx += 1
        finally:
            cap.release()

        return df