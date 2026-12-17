"""
biomechanics_engine.py (v4.5 — Гибридный подход, исправлена проверка тремора)
Кинематика и фазы: Hand приоритет, Pose fallback (запястье).
Тремор: ТОЛЬКО Hand (Pose не даёт микродвижений пальцев).
Проверка тремора: по суммарной длительности сегментов, а не по общему покрытию Hand.
В метриках добавлено поле wrist_source_distribution — чтобы видеть,
какая доля кадров посчитана по Hand, какая по Pose.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from config import (
    V_MAX, MIN_RUN_SEC, MIN_RUN_FRAMES_FLOOR, MIN_COVERAGE,
    MIN_TREMOR_SEC, MIN_TREMOR_SEGMENT_SEC, TREMOR_PHASES_WHITELIST,
    SMOOTH_WINDOW, SMOOTH_POLY, HAMPSEL_HALF_WINDOW, HAMPSEL_N_SIGMAS,
    BONES, BONE_LOCAL_WINDOW_SEC, BONE_LOCAL_TOLERANCE, BOUNDS_MARGIN,
    LANDMARK_GROUPS, UNITS_2D, USE_Z,
)


def _isfinite_all(*arrs):
    m = np.ones(len(arrs[0]), dtype=bool)
    for a in arrs:
        m &= np.isfinite(a)
    return m


class BiomechanicsEngine:

    @staticmethod
    def smooth(signal, window=SMOOTH_WINDOW, poly=SMOOTH_POLY):
        signal = np.asarray(signal, dtype=float)
        n = len(signal)
        if n < 5 or not np.all(np.isfinite(signal)):
            return signal
        w = min(window, n if n % 2 == 1 else n - 1)
        if w < 5:
            return signal
        return savgol_filter(signal, w, min(poly, w - 1))

    @staticmethod
    def compute_kinematics_unified(x, y, t, deriv=1):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        t = np.asarray(t, dtype=float)
        n = len(x)
        if n < 5:
            return np.zeros(n), np.zeros(n)
        w = min(SMOOTH_WINDOW, n if n % 2 == 1 else n - 1)
        if w < 5:
            return np.zeros(n), np.zeros(n)
        dt = np.median(np.diff(t)) if len(t) > 1 else 1.0 / 60.0
        if dt <= 0:
            dt = 1.0 / 60.0
        vx = savgol_filter(x, w, min(SMOOTH_POLY, w - 1), deriv=deriv, delta=dt)
        vy = savgol_filter(y, w, min(SMOOTH_POLY, w - 1), deriv=deriv, delta=dt)
        return vx, vy

    @staticmethod
    def compute_velocity(x, y, t, z=None):
        vx, vy = BiomechanicsEngine.compute_kinematics_unified(x, y, t, deriv=1)
        if z is not None:
            vz, _ = BiomechanicsEngine.compute_kinematics_unified(z, np.zeros_like(z), t, deriv=1)
            return np.sqrt(vx**2 + vy**2 + vz**2)
        return np.sqrt(vx**2 + vy**2)

    @staticmethod
    def compute_acceleration(x, y, t):
        ax, ay = BiomechanicsEngine.compute_kinematics_unified(x, y, t, deriv=2)
        return np.sqrt(ax**2 + ay**2)

    @staticmethod
    def compute_jerk(x, y, t):
        jx, jy = BiomechanicsEngine.compute_kinematics_unified(x, y, t, deriv=3)
        return np.sqrt(jx**2 + jy**2)

    @staticmethod
    def hampel_mask(x_or_signal, y=None, half_window=HAMPSEL_HALF_WINDOW, n_sigmas=HAMPSEL_N_SIGMAS):
        if y is not None:
            mx = BiomechanicsEngine.hampel_mask(x_or_signal, half_window=half_window, n_sigmas=n_sigmas)
            my = BiomechanicsEngine.hampel_mask(y, half_window=half_window, n_sigmas=n_sigmas)
            return mx | my

        signal = np.asarray(x_or_signal, dtype=float)
        n = len(signal)
        mask = np.zeros(n, dtype=bool)
        for i in range(n):
            lo = max(0, i - half_window)
            hi = min(n, i + half_window + 1)
            window = signal[lo:hi]
            finite = window[np.isfinite(window)]
            if len(finite) < 3:
                continue
            med = np.median(finite)
            mad = np.median(np.abs(finite - med))
            if mad < 1e-9:
                continue
            if np.isfinite(signal[i]) and abs(signal[i] - med) > n_sigmas * 1.4826 * mad:
                mask[i] = True
        return mask

    @staticmethod
    def reject_jumps(wx, wy, t, v_max):
        wx = np.asarray(wx, dtype=float)
        wy = np.asarray(wy, dtype=float)
        t = np.asarray(t, dtype=float)
        n = len(wx)
        jmp = np.zeros(n, dtype=bool)
        if n < 2:
            return wx, wy, jmp
        dt = np.diff(t)
        dx = np.diff(wx)
        dy = np.diff(wy)
        with np.errstate(invalid='ignore', divide='ignore'):
            speed = np.hypot(dx, dy) / np.where(dt > 0, dt, np.nan)
        jumps = np.isfinite(speed) & (speed > v_max)
        jmp[:-1] |= jumps
        jmp[1:] |= jumps
        return wx, wy, jmp

    @staticmethod
    def bone_relative_deviation(arr, fps):
        T, N, _ = arr.shape
        n_bones = len(BONES)
        dev = np.full((T, n_bones), np.nan)
        if T < 3:
            return dev
        lengths = np.zeros((T, n_bones))
        for b, (i, j) in enumerate(BONES):
            lengths[:, b] = np.hypot(*(arr[:, i, :2] - arr[:, j, :2]).T)
        win = max(3, int(round(BONE_LOCAL_WINDOW_SEC * fps)))
        if win % 2 == 0:
            win += 1
        half = win // 2
        for b in range(n_bones):
            L = lengths[:, b]
            for k in range(T):
                lo = max(0, k - half)
                hi = min(T, k + half + 1)
                w = L[lo:hi]
                w = w[np.isfinite(w)]
                if len(w) < 3:
                    continue
                med = np.median(w)
                if med < 1e-9:
                    continue
                if np.isfinite(L[k]):
                    dev[k, b] = abs(L[k] - med) / med
        return dev

    @staticmethod
    def landmark_bone_validity(arr_iso, fps, tolerance=BONE_LOCAL_TOLERANCE):
        T, N, _ = arr_iso.shape
        valid = np.ones((T, N), dtype=bool)
        if T < 3:
            return valid

        dev = BiomechanicsEngine.bone_relative_deviation(
            np.concatenate([arr_iso, np.zeros((T, N, 1))], axis=2), fps
        )

        for b, (i, j) in enumerate(BONES):
            bad = np.isfinite(dev[:, b]) & (dev[:, b] > tolerance)
            valid[bad, i] = False
            valid[bad, j] = False

        return valid

    @staticmethod
    def valid_runs(mask, min_frames=MIN_RUN_FRAMES_FLOOR):
        mask = np.asarray(mask, dtype=bool)
        n = len(mask)
        runs = []
        start = None
        for i in range(n):
            if mask[i] and start is None:
                start = i
            elif not mask[i] and start is not None:
                if i - start >= min_frames:
                    runs.append((start, i))
                start = None
        if start is not None and n - start >= min_frames:
            runs.append((start, n))
        return runs

    # ================== ГИБРИДНЫЙ ЗАПЯСТЬЕ ==================
    @staticmethod
    def get_combined_wrist(attempt_data, hand_side, aspect, pose_vis_min=0.30):
        """
        Возвращает (x, y, source_mask) где source_mask:
            0 = нет данных, 1 = Hand (приоритет), 2 = Pose (fallback).
        Hand берётся только если meas_{side}=True (валидные кадры).
        Pose берётся если pose_wrist_vis >= pose_vis_min и координаты конечны.
        """
        n = len(attempt_data)
        hand_x = attempt_data[f'x_0_{hand_side}'].values * aspect if f'x_0_{hand_side}' in attempt_data.columns else np.full(n, np.nan)
        hand_y = attempt_data[f'y_0_{hand_side}'].values if f'y_0_{hand_side}' in attempt_data.columns else np.full(n, np.nan)
        meas_col = f'meas_{hand_side}'
        meas = attempt_data[meas_col].values.astype(bool) if meas_col in attempt_data.columns else np.zeros(n, dtype=bool)

        pose_x = attempt_data[f'pose_wrist_x_{hand_side}'].values * aspect if f'pose_wrist_x_{hand_side}' in attempt_data.columns else np.full(n, np.nan)
        pose_y = attempt_data[f'pose_wrist_y_{hand_side}'].values if f'pose_wrist_y_{hand_side}' in attempt_data.columns else np.full(n, np.nan)
        pose_vis = attempt_data[f'pose_wrist_vis_{hand_side}'].values if f'pose_wrist_vis_{hand_side}' in attempt_data.columns else np.full(n, np.nan)

        hand_ok = meas & np.isfinite(hand_x) & np.isfinite(hand_y)
        pose_ok = (~hand_ok) & np.isfinite(pose_x) & np.isfinite(pose_y) & (np.isfinite(pose_vis) & (pose_vis >= pose_vis_min))

        combined_x = np.where(hand_ok, hand_x, np.where(pose_ok, pose_x, np.nan))
        combined_y = np.where(hand_ok, hand_y, np.where(pose_ok, pose_y, np.nan))
        source = np.where(hand_ok, 1, np.where(pose_ok, 2, 0)).astype(np.int8)

        return combined_x, combined_y, source
    # ========================================================

    def extract_metrics(self, df, attempts, fps=60):
        aspect = float(df.attrs.get('aspect', 1.0)) if hasattr(df, 'attrs') else 1.0
        ts_all = df['timestamp'].values.astype(float)
        min_run = max(MIN_RUN_FRAMES_FLOOR, int(np.ceil(MIN_RUN_SEC * fps)))
        all_metrics = []

        for attempt in attempts:
            start, end = int(attempt['start_frame']), int(attempt['end_frame'])
            hand_side = attempt['hand_side']
            attempt_data = df.iloc[start:end]
            n = len(attempt_data)
            if n < 10:
                continue

            t = ts_all[start:end]
            metrics = {
                'attempt_id': attempt.get('attempt_id', len(all_metrics)),
                'hand_side': hand_side,
                'duration': attempt['duration'],
                'n_frames': n,
                'units': UNITS_2D,
            }

            # === Гибридное запястье для кинематики и фаз ===
            x_w_full, y_w_full, wrist_src = self.get_combined_wrist(attempt_data, hand_side, aspect)
            meas_w = wrist_src > 0  # валидно, если есть хотя бы один источник
            # ===============================================

            # Чистый Hand для тремора (Pose не подходит)
            meas_col_hand = f'meas_{hand_side}'
            meas_hand_only = attempt_data[meas_col_hand].values.astype(bool) if meas_col_hand in attempt_data.columns else np.zeros(n, dtype=bool)

            # Покрытие (гибридное)
            wrist_coverage = float(meas_w.mean()) if n > 0 else 0.0
            # Покрытие (только Hand — для тремора)
            hand_coverage = float(meas_hand_only.mean()) if n > 0 else 0.0

            # Распределение источников
            n_hand = int(np.sum(wrist_src == 1))
            n_pose = int(np.sum(wrist_src == 2))
            n_none = int(np.sum(wrist_src == 0))
            metrics['wrist_source_distribution'] = {
                'hand': n_hand, 'pose_fallback': n_pose, 'none': n_none,
                'hand_frac': n_hand / n if n > 0 else 0.0,
                'pose_frac': n_pose / n if n > 0 else 0.0,
            }

            reject_col = f'reject_{hand_side}'
            rej = attempt_data[reject_col].values if reject_col in attempt_data.columns else np.zeros(n, dtype=int)
            jumps_rejected = int(np.sum(rej == 3))
            bone_rejected = int(np.sum(rej == 1))
            oob_rejected = int(np.sum(rej == 4))

            valid_runs_w = self.valid_runs(meas_w, min_frames=min_run)
            wrist_valid_segments = len(valid_runs_w)
            wrist_longest_segment_sec = 0.0
            if valid_runs_w:
                longest = max(valid_runs_w, key=lambda r: r[1] - r[0])
                t_seg = t[longest[0]:longest[1]]
                wrist_longest_segment_sec = float(t_seg[-1] - t_seg[0]) if len(t_seg) > 1 else 0.0

            # ================== ТРЕМОР-СЕГМЕНТЫ (ТОЛЬКО Hand, по фазам) ==================
            phases = attempt.get('phases', {})
            tremor_phases = [p for p in TREMOR_PHASES_WHITELIST if p in phases]

            wrist_tremor_segments = []
            wrist_tremor_total_sec = 0.0

            if tremor_phases:
                for phase_name in tremor_phases:
                    p_start_rel, p_end_rel = phases[phase_name]
                    if p_end_rel - p_start_rel < min_run:
                        continue
                    phase_meas = meas_hand_only[p_start_rel:p_end_rel]
                    phase_t = t[p_start_rel:p_end_rel]
                    phase_x = attempt_data[f'x_0_{hand_side}'].values[p_start_rel:p_end_rel] * aspect
                    phase_y = attempt_data[f'y_0_{hand_side}'].values[p_start_rel:p_end_rel]

                    phase_runs = self.valid_runs(phase_meas, min_frames=min_run)
                    for (s, e) in phase_runs:
                        seg_len_sec = float(phase_t[e - 1] - phase_t[s]) if e - s > 1 else 0.0
                        if seg_len_sec >= MIN_TREMOR_SEGMENT_SEC:
                            wrist_tremor_segments.append((phase_x[s:e], phase_y[s:e]))
                            wrist_tremor_total_sec += seg_len_sec
            else:
                for (s, e) in self.valid_runs(meas_hand_only, min_frames=min_run):
                    seg_len_sec = float(t[e - 1] - t[s]) if e - s > 1 else 0.0
                    if seg_len_sec >= MIN_TREMOR_SEGMENT_SEC:
                        wrist_tremor_segments.append((x_w_full[s:e], y_w_full[s:e]))
                        wrist_tremor_total_sec += seg_len_sec

            # Hampel по скорости гибридного запястья
            hampel_rejected = 0
            nan_in_derivatives = 0
            if meas_w.sum() >= 5:
                idx = np.where(meas_w)[0]
                x_m, y_m, t_m = x_w_full[idx], y_w_full[idx], t[idx]
                vx, vy = self.compute_kinematics_unified(x_m, y_m, t_m, deriv=1)
                speed = np.sqrt(vx**2 + vy**2)
                h_mask = self.hampel_mask(speed)
                hampel_rejected = int(h_mask.sum())
                nan_in_derivatives = int(np.sum(~np.isfinite(vx) | ~np.isfinite(vy)))

            # Кинематика по всей попытке (гибридное запястье)
            if meas_w.sum() >= min_run:
                idx = np.where(meas_w)[0]
                x_m, y_m, t_m = x_w_full[idx], y_w_full[idx], t[idx]
                v_all = self.compute_velocity(x_m, y_m, t_m)
                j_all = self.compute_jerk(x_m, y_m, t_m)
                mean_velocity = float(np.nanmean(v_all))
                std_velocity = float(np.nanstd(v_all))
                mean_jerk = float(np.nanmean(np.abs(j_all)))
            else:
                mean_velocity = float('nan')
                std_velocity = float('nan')
                mean_jerk = float('nan')

            metrics['mean_velocity_all_landmarks'] = mean_velocity
            metrics['std_velocity_all_landmarks'] = std_velocity
            metrics['mean_jerk_all_landmarks'] = mean_jerk

            # Энтропия траектории (гибридное запястье)
            if meas_w.sum() >= min_run:
                idx = np.where(meas_w)[0]
                x_m, y_m = x_w_full[idx], y_w_full[idx]
                xr = x_m - x_m.min()
                yr = y_m - y_m.min()
                rx = xr.max() if xr.max() > 0 else 1.0
                ry = yr.max() if yr.max() > 0 else 1.0
                gx = np.clip((xr / rx * 16).astype(int), 0, 15)
                gy = np.clip((yr / ry * 16).astype(int), 0, 15)
                hist = np.zeros((16, 16))
                for a, b in zip(gx, gy):
                    hist[a, b] += 1
                p = hist / hist.sum()
                p = p[p > 0]
                metrics['trajectory_entropy'] = float(-np.sum(p * np.log2(p)))
            else:
                metrics['trajectory_entropy'] = float('nan')

            # Группы точек (только Hand, без Pose fallback — Pose не даёт пальцев)
            group_metrics = {}
            for group_name, indices in LANDMARK_GROUPS.items():
                vels = []
                for k in indices:
                    col_x = f'x_{k}_{hand_side}'
                    col_y = f'y_{k}_{hand_side}'
                    if col_x not in attempt_data.columns or col_y not in attempt_data.columns:
                        continue
                    xk = attempt_data[col_x].values * aspect
                    yk = attempt_data[col_y].values
                    if meas_hand_only.sum() < 5:
                        continue
                    idx = np.where(meas_hand_only)[0]
                    v = self.compute_velocity(xk[idx], yk[idx], t[idx])
                    vels.append(float(np.nanmean(v)))
                group_metrics[group_name] = {'mean_vel': float(np.nanmean(vels))} if vels else None

            metrics['group_metrics'] = group_metrics

            metrics['quality'] = {
                'frame_level_rejected': int(np.sum(rej > 0)),
                'bone_rejected_points': bone_rejected,
                'out_of_bounds_points': oob_rejected,
                'hampel_rejected': hampel_rejected,
                'jumps_rejected': jumps_rejected,
                'nan_in_derivatives': nan_in_derivatives,
                'wrist_valid_segments': wrist_valid_segments,
                'wrist_longest_segment_sec': wrist_longest_segment_sec,
            }

            # Eligibility: кинематика/обучение по гибриду, тремор по суммарной длительности сегментов
            measured_fraction = wrist_coverage
            hand_fraction = hand_coverage
            longest_sec = wrist_longest_segment_sec
            reasons = []

            kin_ok = measured_fraction >= 0.70 and longest_sec >= 1.0
            # Тремор: проверяем по суммарной длительности сегментов, а не по общему покрытию Hand
            tr_ok = wrist_tremor_total_sec >= MIN_TREMOR_SEC
            lr_ok = measured_fraction >= 0.70 and longest_sec >= 1.0

            if measured_fraction < 0.70:
                reasons.append(f"low coverage {measured_fraction:.0%}")
            if longest_sec < 1.0:
                reasons.append(f"short longest segment {longest_sec:.2f}s")
            if not tr_ok:
                reasons.append(f"tremor segments {wrist_tremor_total_sec:.2f}s < {MIN_TREMOR_SEC}s")

            metrics['eligibility'] = {
                'kinematics': kin_ok, 'tremor': tr_ok, 'learning': lr_ok,
                'reasons': reasons,
            }
            metrics['insufficient_hand_data'] = not kin_ok
            metrics['wrist_coverage'] = wrist_coverage
            metrics['wrist_measured_coverage'] = measured_fraction
            metrics['hand_coverage'] = hand_fraction
            metrics['wrist_jumps_rejected'] = jumps_rejected
            metrics['wrist_tremor_segments'] = wrist_tremor_segments
            metrics['wrist_tremor_total_sec'] = wrist_tremor_total_sec

            # ================== ФАЗОВЫЕ МЕТРИКИ (гибридное запястье, с защитой от NaN) ==================
            phase_metrics = {}
            for phase_name, (p_start, p_end) in phases.items():
                p_start_rel = p_start - start
                p_end_rel = p_end - start
                if p_end_rel - p_start_rel < min_run:
                    continue
                t_phase = t[p_start_rel:p_end_rel]
                x_ph = x_w_full[p_start_rel:p_end_rel]
                y_ph = y_w_full[p_start_rel:p_end_rel]
                src_ph = wrist_src[p_start_rel:p_end_rel]

                valid_phase = np.isfinite(x_ph) & np.isfinite(y_ph)
                if valid_phase.sum() < min_run:
                    continue

                x_ph_valid = x_ph[valid_phase]
                y_ph_valid = y_ph[valid_phase]
                t_phase_valid = t_phase[valid_phase]
                src_phase_valid = src_ph[valid_phase]

                v_phase = self.compute_velocity(x_ph_valid, y_ph_valid, t_phase_valid)
                j_phase = self.compute_jerk(x_ph_valid, y_ph_valid, t_phase_valid)
                phase_metrics[phase_name] = {
                    'mean_vel': float(np.nanmean(v_phase)),
                    'mean_jerk': float(np.nanmean(np.abs(j_phase))),
                    'duration': float(t_phase_valid[-1] - t_phase_valid[0]) if len(t_phase_valid) > 1 else 0.0,
                    'n_valid_frames': int(valid_phase.sum()),
                    'n_total_frames': int(p_end_rel - p_start_rel),
                    'hand_frac': float(np.mean(src_phase_valid == 1)),
                    'pose_frac': float(np.mean(src_phase_valid == 2)),
                }

            if phase_metrics:
                metrics['phase_metrics'] = phase_metrics

            all_metrics.append(metrics)

        return all_metrics