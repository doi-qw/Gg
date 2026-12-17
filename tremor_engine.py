"""
tremor_engine.py (v4.2 — Этап 3)

Принципы:
1. На вход подаются КООРДИНАТЫ (x, y) запястья по НЕПРЕРЫВНЫМ ИЗМЕРЕННЫМ кускам.
   Скорость на вход НЕ подаётся: дифференцирование умножает спектр на 2*pi*f
   и задирает высокочастотный шум MediaPipe.
2. Каждый кусок проверяется отдельно: конечность, длительность в СЕКУНДАХ,
   регулярность временной сетки, Найквист, частотное разрешение.
3. Пропуски НЕ затыкаются средним/интерполяцией. Негодный кусок отбрасывается
   с явной причиной, которая уходит в отчёт.
4. Мощность полосы = ИНТЕГРАЛ PSD по полосе (а не сумма бинов).
5. 2D PSD = PSD_x + PSD_y на единой сетке частот.
6. Если данных недостаточно — возвращается статус insufficient_*, а не нули.
7. Названия полос нейтральные: диапазон частот сам по себе не является
   диагностическим признаком заболевания.

Единицы: координаты — в высотах кадра (изотропная система x*aspect, y).
         PSD — (высоты кадра)^2 / Гц, мощность — (высоты кадра)^2.
         Это НЕ физические мм.
"""
import logging

import numpy as np
from scipy.signal import welch, butter, sosfiltfilt, detrend
try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

from config import (
    MIN_TREMOR_SEC,
    MIN_TREMOR_SEGMENT_SEC,
    TREMOR_HP_HZ,
    TREMOR_HP_ORDER,
    TREMOR_BAND_PARKINSONIAN,
    TREMOR_BAND_PHYSIOLOGICAL,
    TREMOR_SEARCH_BAND,
    TREMOR_PSD_NPERSEG,
    TREMOR_PSD_NOVERLAP,
)

log = logging.getLogger('motor.tremor')

# Максимально допустимый шаг сетки частот. При худшем разрешении
# разделить полосы 3-7 и 8-12 Гц нельзя — частота не выдаётся.
MAX_FREQ_RESOLUTION_HZ = 1.0

# Минимальная выраженность пика над медианным фоном полосы поиска.
# Если пик не выражен — доминирующая частота не выдаётся (это шум, не ритм).
MIN_PEAK_SNR = 3.0

# Минимум сэмплов на кусок для численной устойчивости filtfilt.
MIN_SEGMENT_SAMPLES = 32

BAND_LOW_NAME = 'power_band_3_7'
BAND_HIGH_NAME = 'power_band_8_12'


class TremorEngine:
    """
    Спектральный анализ тремора по координатам запястья.

    fs — ЧАСТОТА СЪЁМКИ (capture_fps), подтверждённая пользователем.
         Если временная шкала не подтверждена — вызывающая сторона вообще
         не должна вызывать этот модуль (см. DiagnosticReporter).
    """

    def __init__(self, fs=60.0,
                 hp_hz=TREMOR_HP_HZ,
                 hp_order=TREMOR_HP_ORDER,
                 min_segment_sec=MIN_TREMOR_SEGMENT_SEC,
                 min_total_sec=MIN_TREMOR_SEC,
                 nperseg_max=TREMOR_PSD_NPERSEG):
        fs = float(fs)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"Некорректный fs={fs}: частота съёмки должна быть > 0")
        self.fs = fs
        self.hp_hz = float(hp_hz)
        self.hp_order = int(hp_order)
        self.min_segment_sec = float(min_segment_sec)
        self.min_total_sec = float(min_total_sec)
        self.nperseg_max = int(nperseg_max)

        self.band_low = tuple(TREMOR_BAND_PARKINSONIAN)     # (3.0, 7.0)
        self.band_high = tuple(TREMOR_BAND_PHYSIOLOGICAL)   # (8.0, 12.0)
        self.search_band = tuple(TREMOR_SEARCH_BAND)        # (3.0, 12.0)
        self.nyq = 0.5 * self.fs

    # ==================================================================
    # ФИЛЬТРЫ (sos — численно устойчиво)
    # ==================================================================
    def _highpass(self, data):
        """Линейный детренд + ФВЧ. На входе — уже проверенный конечный массив."""
        data = detrend(np.asarray(data, dtype=float), type='linear')
        if self.hp_hz <= 0 or self.hp_hz >= self.nyq:
            return data
        sos = butter(self.hp_order, self.hp_hz / self.nyq, btype='highpass', output='sos')
        padlen = self._safe_padlen(sos, len(data))
        if padlen is None:
            return data
        return sosfiltfilt(sos, data, padlen=padlen)

    def _bandpass(self, data, low_hz, high_hz, order=4):
        data = detrend(np.asarray(data, dtype=float), type='linear')
        low = max(low_hz, 1e-6) / self.nyq
        high = high_hz / self.nyq
        if high >= 1.0 or low >= high:
            return np.zeros_like(data)
        sos = butter(order, [low, high], btype='bandpass', output='sos')
        padlen = self._safe_padlen(sos, len(data))
        if padlen is None:
            return np.zeros_like(data)
        return sosfiltfilt(sos, data, padlen=padlen)

    @staticmethod
    def _safe_padlen(sos, n):
        """padlen для filtfilt, но не длиннее самого сигнала."""
        default = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()),
                                             int((sos[:, 5] == 0).sum())))
        if n <= default:
            if n < 8:
                return None
            return n - 1
        return default

    # ==================================================================
    # ПОДГОТОВКА И ПРОВЕРКА КУСКА
    # ==================================================================
    def _prepare_segment(self, seg, idx):
        """
        seg: (x, y) или (x, y, t).
        Возвращает dict: {'ok', 'reason', 'x', 'y', 'n', 'duration_sec', 'idx'}
        """
        info = {'ok': False, 'reason': '', 'x': None, 'y': None,
                'n': 0, 'duration_sec': 0.0, 'idx': idx}

        if seg is None or len(seg) < 2:
            info['reason'] = f'кусок {idx}: пустой или неполный'
            return info

        x = np.asarray(seg[0], dtype=float).ravel()
        y = np.asarray(seg[1], dtype=float).ravel()
        t = np.asarray(seg[2], dtype=float).ravel() if len(seg) >= 3 else None

        n = min(len(x), len(y))
        if t is not None:
            n = min(n, len(t))
        x, y = x[:n], y[:n]
        if t is not None:
            t = t[:n]
        info['n'] = int(n)

        if n < MIN_SEGMENT_SAMPLES:
            info['reason'] = f'кусок {idx}: {n} сэмплов < {MIN_SEGMENT_SAMPLES}'
            return info

        # NaN НЕ затыкаем: кусок с пропуском не является непрерывным измерением
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            bad = int(np.sum(~np.isfinite(x) | ~np.isfinite(y)))
            info['reason'] = f'кусок {idx}: {bad} неконечных значений (пропуск внутри куска)'
            return info

        # Длительность и регулярность сетки — по РЕАЛЬНЫМ меткам, если они есть
        if t is not None and np.isfinite(t).all() and n > 2:
            dts = np.diff(t)
            if np.any(dts <= 0):
                info['reason'] = f'кусок {idx}: немонотонные временные метки'
                return info
            duration = float(t[-1] - t[0])
            dt_med = float(np.median(dts))
            fs_local = 1.0 / dt_med if dt_med > 0 else 0.0
            if fs_local <= 0:
                info['reason'] = f'кусок {idx}: нулевой интервал времени'
                return info
            # нерегулярная сетка: Welch предполагает равномерную дискретизацию
            if np.max(np.abs(dts - dt_med)) > 0.20 * dt_med:
                info['reason'] = (f'кусок {idx}: нерегулярная временная сетка '
                                  f'(разброс dt > 20%) — спектр недостоверен')
                return info
            if abs(fs_local - self.fs) > 0.10 * self.fs:
                info['reason'] = (f'кусок {idx}: локальный fs={fs_local:.2f} '
                                  f'≠ заявленному {self.fs:.2f}')
                return info
        else:
            duration = float((n - 1) / self.fs)

        info['duration_sec'] = duration
        if duration < self.min_segment_sec:
            info['reason'] = (f'кусок {idx}: длительность {duration:.2f} с < '
                              f'{self.min_segment_sec:.2f} с')
            return info

        info.update(ok=True, x=x, y=y)
        return info

    # ==================================================================
    # PSD
    # ==================================================================
    def _nperseg_for(self, n):
        """nperseg с проверкой частотного разрешения."""
        nperseg = int(min(self.nperseg_max, n))
        if nperseg < MIN_SEGMENT_SAMPLES:
            return None, None
        df = self.fs / nperseg
        if df > MAX_FREQ_RESOLUTION_HZ:
            return None, df
        return nperseg, df

    def _psd_segment(self, x, y, nperseg):
        """PSD одного непрерывного куска. Возвращает (freqs, psd_2d)."""
        x_hp = self._highpass(x)
        y_hp = self._highpass(y)
        noverlap = int(min(TREMOR_PSD_NOVERLAP, nperseg // 2))
        fx, px = welch(x_hp, fs=self.fs, window='hann',
                       nperseg=nperseg, noverlap=noverlap, detrend=False)
        fy, py = welch(y_hp, fs=self.fs, window='hann',
                       nperseg=nperseg, noverlap=noverlap, detrend=False)
        if not np.array_equal(fx, fy):
            # при одинаковых параметрах сетки обязаны совпадать
            py = np.interp(fx, fy, py)
        return fx, px + py

    def compute_psd_segments(self, segments):
        """
        segments: список (x, y) или (x, y, t) — непрерывные измеренные куски.
        Возвращает (freqs, psd_avg, info) либо (None, None, info).
        info содержит причины отбраковки кусков и параметры спектра.
        """
        info = {'used': [], 'rejected': [], 'nperseg': None,
                'freq_resolution_hz': None, 'total_duration_sec': 0.0}

        if not segments:
            info['rejected'].append('список кусков пуст')
            return None, None, info

        if self.fs < 2.0 * self.search_band[1]:
            info['rejected'].append(
                f'fs={self.fs:.2f} Гц ниже Найквиста для полосы до '
                f'{self.search_band[1]:.1f} Гц')
            return None, None, info

        prepared = [self._prepare_segment(s, i) for i, s in enumerate(segments)]
        good = [p for p in prepared if p['ok']]
        info['rejected'] = [p['reason'] for p in prepared if not p['ok']]

        if not good:
            return None, None, info

        total_sec = sum(p['duration_sec'] for p in good)
        info['total_duration_sec'] = float(total_sec)
        if total_sec < self.min_total_sec:
            info['rejected'].append(
                f'суммарная длительность {total_sec:.2f} с < {self.min_total_sec:.2f} с')
            return None, None, info

        # Единый nperseg по самому короткому пригодному куску —
        # иначе сетки частот разные и усреднять нечего.
        n_min = min(p['n'] for p in good)
        nperseg, df = self._nperseg_for(n_min)
        info['freq_resolution_hz'] = None if df is None else float(df)
        if nperseg is None:
            info['rejected'].append(
                f'частотное разрешение {df:.2f} Гц хуже {MAX_FREQ_RESOLUTION_HZ:.2f} Гц '
                f'(кусок слишком короткий: {n_min} сэмплов при fs={self.fs:.1f})')
            return None, None, info
        info['nperseg'] = int(nperseg)

        all_psd, weights, freqs = [], [], None
        for p in good:
            f, psd = self._psd_segment(p['x'], p['y'], nperseg)
            if freqs is None:
                freqs = f
            all_psd.append(psd)
            weights.append(p['duration_sec'])
            info['used'].append({'idx': p['idx'], 'n': p['n'],
                                 'duration_sec': p['duration_sec']})

        w = np.asarray(weights, dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
        psd_avg = np.zeros_like(all_psd[0])
        for wi, pi in zip(w, all_psd):
            psd_avg += wi * pi
        return freqs, psd_avg, info

    # ==================================================================
    # ПОИСК ДОМИНИРУЮЩЕЙ ЧАСТОТЫ
    # ==================================================================
    @staticmethod
    def find_dominant_frequency(freqs, psd, low=3.0, high=12.0):
        """Доминирующая частота в полосе [low, high]. float или None."""
        if freqs is None or psd is None or len(freqs) == 0:
            return None
        mask = (freqs >= low) & (freqs <= high)
        if not np.any(mask):
            return None
        f_m, p_m = freqs[mask], psd[mask]
        if not np.isfinite(p_m).any() or np.max(p_m) <= 0:
            return None
        return float(f_m[int(np.argmax(p_m))])

    @staticmethod
    def peak_snr(freqs, psd, dom_freq, low=3.0, high=12.0):
        """Отношение пика к медианному фону полосы поиска."""
        if dom_freq is None or freqs is None or psd is None:
            return None
        mask = (freqs >= low) & (freqs <= high)
        if not np.any(mask):
            return None
        p_m = psd[mask]
        bg = float(np.median(p_m))
        peak = float(np.max(p_m))
        if bg <= 0:
            return None
        return float(peak / bg)

    @staticmethod
    def _band_power(freqs, psd, band):
        """ИНТЕГРАЛ PSD по полосе (единицы^2), а не сумма бинов."""
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if np.count_nonzero(mask) < 2:
            return None
        return float(trapezoid(psd[mask], freqs[mask]))

    # ==================================================================
    # ГЛАВНЫЙ ВХОД
    # ==================================================================
    def extract_tremor_features(self, segments):
        """
        segments: список (x, y) или (x, y, t) — координаты запястья
                  в высотах кадра, по каждому НЕПРЕРЫВНОМУ ИЗМЕРЕННОМУ куску.
        Возвращает dict. При недостатке данных status='insufficient_length'
        или 'insufficient_data' и числовые поля = None (НЕ нули).
        """
        base = {
            'status': 'insufficient_data',
            'dominant_frequency': None,
            BAND_LOW_NAME: None,
            BAND_HIGH_NAME: None,
            'amplitude_band_3_7': None,
            'amplitude_band_8_12': None,
            'band_power_ratio': None,
            'peak_snr': None,
            'n_samples_total': 0,
            'n_segments': 0,
            'n_segments_input': len(segments) if segments else 0,
            'fs': self.fs,
            'freq_resolution_hz': None,
            'total_duration_sec': 0.0,
            'units': 'frame_heights^2 (2D, не физические мм)',
            'hp_hz': self.hp_hz,
            'search_band_hz': list(self.search_band),
            'reasons': [],
        }

        if not segments:
            base['reasons'] = ['нет валидных непрерывных кусков запястья']
            return base

        n_input = sum(min(len(s[0]), len(s[1])) for s in segments if s is not None and len(s) >= 2)
        base['n_samples_total'] = int(n_input)

        freqs, psd, info = self.compute_psd_segments(segments)
        base['reasons'] = list(info['rejected'])
        base['freq_resolution_hz'] = info['freq_resolution_hz']
        base['total_duration_sec'] = info['total_duration_sec']

        if freqs is None or psd is None:
            # коротких данных не было вовсе -> insufficient_length, иначе insufficient_data
            total_input_sec = n_input / self.fs if self.fs > 0 else 0.0
            if total_input_sec < self.min_total_sec:
                base['status'] = 'insufficient_length'
                base['min_duration_required_sec'] = self.min_total_sec
            else:
                base['status'] = 'insufficient_data'
            return base

        used = info['used']
        base['n_segments'] = len(used)
        base['n_samples_total'] = int(sum(u['n'] for u in used))
        base['segments_used'] = used

        p_low = self._band_power(freqs, psd, self.band_low)
        p_high = self._band_power(freqs, psd, self.band_high)

        dom = self.find_dominant_frequency(freqs, psd, *self.search_band)
        snr = self.peak_snr(freqs, psd, dom, *self.search_band)

        if dom is not None and (snr is None or snr < MIN_PEAK_SNR):
            base['reasons'].append(
                f'пик не выражен над фоном (SNR={snr if snr is None else round(snr, 2)} '
                f'< {MIN_PEAK_SNR}) — доминирующая частота не выдаётся')
            dom = None

        # Амплитуды — RMS полосовых координат, взвешенно по длительности кусков
        amp_low = self._band_amplitude(segments, used, self.band_low)
        amp_high = self._band_amplitude(segments, used, self.band_high)

        ratio = None
        if p_low is not None and p_high is not None and p_high > 0:
            ratio = float(p_low / p_high)

        base.update({
            'status': 'ok',
            'dominant_frequency': dom,
            BAND_LOW_NAME: p_low,
            BAND_HIGH_NAME: p_high,
            'amplitude_band_3_7': amp_low,
            'amplitude_band_8_12': amp_high,
            'band_power_ratio': ratio,
            'peak_snr': snr,
            'nperseg': info['nperseg'],
        })
        return base

    def _band_amplitude(self, segments, used, band):
        """Взвешенный по длительности RMS полосового сигнала (2 оси)."""
        if not used or band[1] >= self.nyq:
            return None
        acc, wsum = 0.0, 0.0
        for u in used:
            seg = segments[u['idx']]
            x = np.asarray(seg[0], dtype=float).ravel()[:u['n']]
            y = np.asarray(seg[1], dtype=float).ravel()[:u['n']]
            xb = self._bandpass(x, *band)
            yb = self._bandpass(y, *band)
            w = u['duration_sec']
            acc += float(np.mean(xb ** 2 + yb ** 2)) * w
            wsum += w
        if wsum <= 0:
            return None
        return float(np.sqrt(acc / wsum))