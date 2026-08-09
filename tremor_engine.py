import numpy as np
from scipy.signal import welch, butter, filtfilt, detrend
import pywt


class TremorEngine:
    def __init__(self, fs=60):
        self.fs = fs

    def butterworth_filter(self, data, lowcut, highcut, order=4):
        """Полосовой фильтр с предварительным удалением тренда"""
        data_detrended = detrend(data)
        nyquist = 0.5 * self.fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, data_detrended)

    def highpass_filter(self, data, cutoff=2.0, order=4):
        """
        Убирает грубое, медленное движение руки (взял-поднёс-выпил,
        обычно ~0.5-1.5 Гц), чтобы в спектре осталась только мелкая
        дрожь (тремор). Без этого шага общее движение руки полностью
        забивает спектр и "доминирующая частота" показывает частоту
        самого действия, а не тремора.
        """
        data_detrended = detrend(data)
        nyquist = 0.5 * self.fs
        norm_cutoff = cutoff / nyquist
        if norm_cutoff >= 1:
            return data_detrended
        b, a = butter(order, norm_cutoff, btype='high')
        return filtfilt(b, a, data_detrended)

    def compute_psd(self, data):
        """Спектральная плотность мощности через Welch"""
        data_clean = data[~np.isnan(data)]
        if len(data_clean) < 64:
            return np.array([]), np.array([])
        freqs, psd = welch(data_clean, self.fs, nperseg=min(256, len(data_clean)))
        return freqs, psd

    def find_dominant_frequency(self, freqs, psd, low=0.5, high=20):
        if len(freqs) == 0 or len(psd) == 0:
            return 0
        mask = (freqs >= low) & (freqs <= high)
        freqs_masked = freqs[mask]
        psd_masked = psd[mask]
        if len(psd_masked) == 0 or np.max(psd_masked) == 0:
            return 0
        dominant_idx = np.argmax(psd_masked)
        return freqs_masked[dominant_idx]

    def wavelet_analysis(self, data, scales=np.arange(1, 128)):
        data_clean = data[~np.isnan(data)]
        if len(data_clean) < 10:
            return np.array([]), np.array([])
        coefs, freqs = pywt.cwt(data_clean, scales, 'morl', 1 / self.fs)
        return coefs, freqs

    def extract_tremor_features(self, velocity_signal):
        if len(velocity_signal) < 64:
            return {
                'dominant_frequency': 0,
                'power_physiological': 0,
                'power_parkinsonian': 0,
                'amplitude_physiological': 0,
                'amplitude_parkinsonian': 0,
                'tremor_ratio': 0
            }

        # Убираем грубое движение руки — иначе весь спектр забит
        # частотой самого действия (~1 Гц), а не тремором.
        # cutoff=2.5 (не 2.0!) — оставляем ЗАПАС между границей фильтра
        # и диапазоном поиска (3-12 Гц), чтобы "хвост" от отфильтрованного
        # медленного движения физически не мог попасть в зону поиска и
        # перевесить там реальный тремор. Порядок фильтра повышен до 6
        # для более резкого среза на границе.
        tremor_only_signal = self.highpass_filter(velocity_signal, cutoff=2.5, order=6)

        tremor_phys = self.butterworth_filter(velocity_signal, 8, 12)
        tremor_park = self.butterworth_filter(velocity_signal, 3, 7)

        # Ищем доминирующую частоту СТРОГО в клинически значимом диапазоне
        # тремора (3-12 Гц, как в самом протоколе), а не 2-20 — так рядом
        # с границей фильтра гарантированно есть запас, а не край в край.
        freqs, psd = self.compute_psd(tremor_only_signal)
        dom_freq = self.find_dominant_frequency(freqs, psd, 3, 12)

        if len(freqs) > 0 and len(psd) > 0:
            mask_phys = (freqs >= 8) & (freqs <= 12)
            mask_park = (freqs >= 3) & (freqs <= 7)
            power_phys = np.sum(psd[mask_phys]) if np.any(mask_phys) else 0
            power_park = np.sum(psd[mask_park]) if np.any(mask_park) else 0
        else:
            power_phys = 0
            power_park = 0

        amplitude_phys = np.sqrt(np.mean(tremor_phys ** 2)) if len(tremor_phys) > 0 else 0
        amplitude_park = np.sqrt(np.mean(tremor_park ** 2)) if len(tremor_park) > 0 else 0

        tremor_ratio = power_park / (power_phys + 1e-6)

        return {
            'dominant_frequency': float(dom_freq),
            'power_physiological': float(power_phys),
            'power_parkinsonian': float(power_park),
            'amplitude_physiological': float(amplitude_phys),
            'amplitude_parkinsonian': float(amplitude_park),
            'tremor_ratio': float(tremor_ratio)
        }


