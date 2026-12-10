"""
phase_engine.py — Автоматическое определение фаз движения (reach / hold / return).
Использует сглаженную Y-координату запястья (MediaPipe: Y=0 верх, Y=1 низ).
Пропуски (NaN) интерполируются — для макро-движения это допустимо.
Все пороги берутся из config.py.
"""
import numpy as np
from scipy.signal import savgol_filter
from config import (
    PHASE_SMOOTH_SEC, PHASE_MIN_AMPLITUDE, PHASE_START_FRAC,
    PHASE_HOLD_FRAC, PHASE_MIN_SEC,
)


class PhaseEngine:

    @staticmethod
    def detect_phases(y_wrist, t, fps):
        """
        y_wrist: 1D array нормализованных Y координат запястья (0=верх, 1=низ).
        t: 1D array временных меток.
        fps: float, частота кадров.

        Возвращает: dict {'reach': (start_idx, end_idx), 'hold': ..., 'return': ...}
        Индексы ОТНОСИТЕЛЬНЫЕ (от 0 до len(y_wrist)).
        Если фазы не найдены — возвращает пустой dict {}.
        """
        n = len(y_wrist)
        if n < 20:
            return {}

        # Маска валидных данных
        valid = np.isfinite(y_wrist)
        if valid.sum() < 10:
            return {}

        # Интерполяция пропусков (для макро-движения допустимо)
        valid_idx = np.where(valid)[0]
        y_interp = np.interp(np.arange(n), valid_idx, y_wrist[valid])

        # Сглаживание для удаления тремора (окно ~0.4 сек)
        win = max(5, int(round(PHASE_SMOOTH_SEC * fps)))
        if win % 2 == 0:
            win += 1
        if win >= 5 and win <= n:
            y_smooth = savgol_filter(y_interp, win, 3)
        else:
            y_smooth = y_interp

        # Базовая линия = среднее положение в начале и конце попытки
        n_base = max(1, n // 10)
        y_baseline = float(np.mean([np.mean(y_smooth[:n_base]), np.mean(y_smooth[-n_base:])]))

        # Находим самую высокую точку (минимальный Y — рука поднята)
        y_min_idx = int(np.argmin(y_smooth))
        y_min = float(y_smooth[y_min_idx])

        amplitude = y_baseline - y_min
        # Если рука почти не двигалась — фаз нет
        if amplitude < PHASE_MIN_AMPLITUDE:
            return {}

        # Пороги
        threshold_start = y_baseline - PHASE_START_FRAC * amplitude
        threshold_hold = y_baseline - PHASE_HOLD_FRAC * amplitude

        # ---- Фаза 1: Reach (от начала падения до входа в зону удержания) ----
        reach_start = 0
        for i in range(y_min_idx):
            if y_smooth[i] < threshold_start:
                reach_start = i
                break

        # ---- Фаза 3: Return (от выхода из зоны удержания до конца) ----
        return_end = n - 1
        for i in range(n - 1, y_min_idx, -1):
            if y_smooth[i] < threshold_start:
                return_end = i
                break

        # ---- Фаза 2: Hold (между reach и return, уточняем по строгому порогу) ----
        hold_start = y_min_idx
        for i in range(y_min_idx, -1, -1):
            if y_smooth[i] > threshold_hold:
                hold_start = i
                break

        hold_end = y_min_idx
        for i in range(y_min_idx, n):
            if y_smooth[i] > threshold_hold:
                hold_end = i
                break

        phases = {
            'reach':  (int(reach_start), int(hold_start)),
            'hold':   (int(hold_start),  int(hold_end)),
            'return': (int(hold_end),    int(return_end) + 1),
        }

        # Фильтруем слишком короткие фазы (шум) — схлопываем в пустую
        min_frames = max(1, int(round(PHASE_MIN_SEC * fps)))
        for k, (s, e) in list(phases.items()):
            if e - s < min_frames:
                phases[k] = (s, s)

        # Проверяем, что hold не пустой (иначе фазы бессмысленны)
        if phases['hold'][1] - phases['hold'][0] < 1:
            return {}

        return phases

    @staticmethod
    def phases_to_absolute(phases, start_frame):
        """Пересчитывает относительные индексы фаз в АБСОЛЮТНЫЕ (от начала видео)."""
        return {k: (v[0] + start_frame, v[1] + start_frame) for k, v in phases.items() if v[1] > v[0]}