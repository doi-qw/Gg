"""
diagnostic_reporter.py (v4.2 — Этап 4)
Интеграция PhaseEngine и CupTrackingEngine.
Фазы определяются автоматически для каждой попытки.
Кружка отслеживается через template matching.
Фазы и координаты кружки пробрасываются в оверлей.
Все пороги из config.py.
"""
import json
import logging
import os
from pathlib import Path
import numpy as np
from config import (
    MIN_TREMOR_SEC, MIN_MEASURED_FRACTION_KINEMATICS, MIN_MEASURED_FRACTION_TREMOR,
    MIN_MEASURED_FRACTION_LEARNING, MIN_CONTINUOUS_SEC_KINEMATICS,
    MIN_CONTINUOUS_SEC_TREMOR, MIN_CONTINUOUS_SEC_LEARNING,
)
from motion_engine import MotionEngine
from biomechanics_engine import BiomechanicsEngine
from tremor_engine import TremorEngine
from learning_engine import LearningEngine
from measurement_confidence_engine import MeasurementConfidenceEngine
from phase_engine import PhaseEngine
from cup_tracking_engine import CupTrackingEngine

log = logging.getLogger('motor.report')


def _finite(v):
    return v is not None and isinstance(v, (int, float, np.floating)) and np.isfinite(v)


def _mean_or_none(vals):
    vals = [float(v) for v in vals if _finite(v)]
    return float(np.mean(vals)) if vals else None


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    return o


def _fs_arg(fps):
    return int(round(fps)) if abs(fps - round(fps)) < 1e-6 else float(fps)


class DiagnosticReporter:

    # ------------------------------------------------------------------
    @staticmethod
    def _trial_tremor(trial, fps):
        """
        Тремор одной попытки. Принимает КООРДИНАТЫ запястья (список сегментов).
        Возвращает dict или None.
        """
        segments = trial.get('wrist_tremor_segments', [])
        if not segments:
            trial['tremor_skipped'] = 'нет валидных непрерывных участков запястья'
            return None
        total_sec = trial.get('wrist_tremor_total_sec', 0.0)
        if total_sec < MIN_TREMOR_SEC:
            trial['tremor_skipped'] = (f'суммарная длительность {total_sec:.2f} с < '
                                       f'{MIN_TREMOR_SEC} с')
            return None
        try:
            eng = TremorEngine(fs=_fs_arg(fps))
            feats = eng.extract_tremor_features(segments)
        except Exception as e:
            log.exception("TremorEngine failed for attempt %s", trial.get('attempt_id'))
            trial['tremor_skipped'] = f'ошибка TremorEngine: {e!r}'
            return None
        if feats is None or feats.get('status') != 'ok':
            trial['tremor_skipped'] = feats.get('status', 'unknown') if feats else 'no result'
            return None
        dom = feats.get('dominant_frequency')
        if dom is None:
            trial['tremor_skipped'] = 'dominant_frequency не найдена в полосе 3-12 Гц'
            feats['dominant_frequency'] = None
        return feats

    # ------------------------------------------------------------------
    def generate_report(self, video_paths, subject_name, real_fps=None,
                        expected_attempts=None, single_attempt=True, effort='normal',
                        target_hand='auto', use_cache=True, swap_handedness=True, out_dir=None,
                        manual_segments=None):
        print(f"\n{'='*60}\nАнализ: {subject_name}\nВидео: {len(video_paths)} файлов\nУровень усилий: {effort}\n{'='*60}\n")
        all_dfs, all_attempts, raw_data = [], [], []
        attempt_counter = 0

        motion_engine = MotionEngine(effort=effort, swap_handedness=swap_handedness, use_cache=use_cache)
        try:
            for i, video_path in enumerate(video_paths):
                print(f"Обработка видео {i+1}/{len(video_paths)}: {video_path}")
                expected = (expected_attempts[i] if expected_attempts is not None
                            and i < len(expected_attempts) else None)
                df, attempts = motion_engine.process_video(
                    video_path, real_fps=real_fps, expected_attempts=expected,
                    single_attempt=single_attempt, target_hand=target_hand,
                    manual_segments=manual_segments)

                for a in attempts:
                    a['source_video_idx'] = i
                    a['source_video'] = video_path
                    a['attempt_id'] = attempt_counter
                    attempt_counter += 1

                all_dfs.append(df)
                all_attempts.append(attempts)
                raw_data.append(None if (df.empty or not attempts) else (df, attempts))
        finally:
            motion_engine.close()

        # ---- Трекинг кружки и определение фаз ----
        print("\n" + "-" * 60 + "\nОтслеживание кружки и определение фаз...")
        cup_engine = CupTrackingEngine()

        for vp, df, attempts in zip(video_paths, all_dfs, all_attempts):
            if df.empty or not attempts:
                continue

            # Определяем сторону руки для трекинга кружки
            hand_side = attempts[0].get('hand_side', 1)

            # Трекинг кружки
            print(f"  Отслеживаю кружку для {os.path.basename(vp)} (рука={'левая' if hand_side == 0 else 'правая'})...")
            df = cup_engine.track(vp, df, side=hand_side)
            print(f"  ✅ Кружка отслежена: {df[f'cup_cx_{hand_side}'].notna().sum()} кадров")

            # Определение фаз для каждой попытки
            for attempt in attempts:
                start, end = attempt['start_frame'], attempt['end_frame']
                y_wrist = df[f'y_0_{hand_side}'].values[start:end]
                t = df['timestamp'].values[start:end]
                fps_v = float(df.attrs.get('capture_fps', 0))

                phases = PhaseEngine.detect_phases(y_wrist, t, fps_v)
                phases_abs = PhaseEngine.phases_to_absolute(phases, start)
                attempt['phases'] = phases
                attempt['phases_abs'] = phases_abs

                if phases_abs:
                    print(f"  📋 Попытка #{attempt['attempt_id']}: фазы -> " +
                          ", ".join(f"{k}:[{v[0]},{v[1]})" for k, v in phases_abs.items()))
                else:
                    print(f"  ⚠️  Попытка #{attempt['attempt_id']}: фазы не найдены.")

        # ---- Биомеханика ----
        biomech = BiomechanicsEngine()
        all_trial_metrics, per_video_trials, skipped = [], [], []
        video_fps = []

        for vp, df, attempts in zip(video_paths, all_dfs, all_attempts):
            fps_v = float(df.attrs.get('capture_fps', 0)) if not df.empty else 0.0
            video_fps.append(fps_v)

            if df.empty or not attempts:
                print("  ⚠️  Попытки не обнаружены для этого видео — пропускаю.")
                per_video_trials.append([])
                continue

            metrics = biomech.extract_metrics(df, attempts, fps=fps_v)
            by_id = {a['attempt_id']: a for a in attempts}
            done = set()

            for m in metrics:
                a = by_id[m['attempt_id']]
                m['source_video'] = a['source_video']
                m['source_video_idx'] = a['source_video_idx']
                m['attempt_window'] = [a['start_frame'], a['end_frame']]
                m['timeline_confirmed'] = bool(df.attrs['timeline']['confirmed'])
                m['phases_abs'] = a.get('phases_abs', {})
                done.add(m['attempt_id'])

            for a in attempts:
                if a['attempt_id'] not in done:
                    skipped.append({'attempt_id': a['attempt_id'],
                                    'source_video': vp,
                                    'reason': 'слишком короткая (<10 кадров)'})

            per_video_trials.append(metrics)
            all_trial_metrics.extend(metrics)

        for k, t in enumerate(all_trial_metrics):
            t['trial_meta'] = {'trial_order': k, 'subject_id': subject_name,
                               'hand_side': t['hand_side'],
                               'cup_condition': None, 'cup_id': None,
                               'task_phase': 'whole_attempt',
                               'attempt_type': 'unspecified'}

        # ---- Тремор ----
        per_attempt_tremor = []
        for t in all_trial_metrics:
            video_idx = t.get('source_video_idx', 0)
            fps_v = video_fps[video_idx] if video_idx < len(video_fps) else 60.0
            elig = t.get('eligibility', {})

            if t.get('insufficient_hand_data') or not elig.get('tremor') or not t.get('timeline_confirmed'):
                t['tremor'] = None
                if not t.get('timeline_confirmed'):
                    t['tremor_skipped'] = 'FPS съёмки не подтверждён (--fps)'
                else:
                    t['tremor_skipped'] = '; '.join(elig.get('reasons', [])) or 'нет данных'
                continue

            feats = self._trial_tremor(t, fps_v)
            t['tremor'] = feats

            if feats is not None:
                per_attempt_tremor.append(feats)
            else:
                print(f"  ⚠️  Попытка {t['attempt_id']}: тремор не считается "
                      f"({t.get('tremor_skipped')}).")

        if per_attempt_tremor:
            dom_freqs = [f['dominant_frequency'] for f in per_attempt_tremor
                         if f.get('dominant_frequency') is not None]
            powers = [f['power_band_3_7'] + f['power_band_8_12']
                      for f in per_attempt_tremor
                      if (f.get('power_band_3_7') or 0) + (f.get('power_band_8_12') or 0) > 0]

            if dom_freqs and powers and len(dom_freqs) == len(powers):
                dom_freq_avg = float(np.average(dom_freqs, weights=powers))
            else:
                dom_freq_avg = _mean_or_none(dom_freqs)

            p37 = float(np.mean([f['power_band_3_7'] for f in per_attempt_tremor
                                 if f.get('power_band_3_7') is not None]))
            p812 = float(np.mean([f['power_band_8_12'] for f in per_attempt_tremor
                                  if f.get('power_band_8_12') is not None]))

            tremor_features = {
                'status': 'ok',
                'n_trials_used': len(per_attempt_tremor),
                'dominant_frequency': dom_freq_avg,
                'power_band_3_7': p37,
                'power_band_8_12': p812,
                'amplitude_band_3_7': _mean_or_none([f['amplitude_band_3_7']
                                                     for f in per_attempt_tremor
                                                     if f.get('amplitude_band_3_7') is not None]),
                'amplitude_band_8_12': _mean_or_none([f['amplitude_band_8_12']
                                                      for f in per_attempt_tremor
                                                      if f.get('amplitude_band_8_12') is not None]),
                'band_power_ratio': (p37 / p812) if p812 > 0 else None,
            }

            for f in per_attempt_tremor:
                if (tremor_features['band_power_ratio'] and
                        f.get('band_power_ratio') and
                        f['band_power_ratio'] > 3 * tremor_features['band_power_ratio'] and
                        f['band_power_ratio'] > 3):
                    print(f"  ⚠️  Отношение полос у попытки аномально "
                          f"({f['band_power_ratio']:.2f}) — проверь отдельно.")
        else:
            tremor_features = {
                'status': 'insufficient_data',
                'n_trials_used': 0,
                'reason': 'нет попыток с достаточным непрерывным измеренным участком запястья '
                          'и подтверждённым FPS',
                'dominant_frequency': None,
                'power_band_3_7': None,
                'power_band_8_12': None,
                'amplitude_band_3_7': None,
                'amplitude_band_8_12': None,
                'band_power_ratio': None,
            }

        # ---- Learning ----
        learn_trials = [t for t in all_trial_metrics
                        if not t.get('insufficient_hand_data')
                        and t.get('eligibility', {}).get('learning')]
        learning_features = None
        learn_fps = next((f for f in video_fps if f > 0), 60.0)

        if len({round(f, 3) for f in video_fps if f > 0}) > 1:
            print("  ⚠️  У видео разный FPS съёмки — LearningEngine получает FPS первого видео.")

        try:
            learning_features = LearningEngine().analyze_session(learn_trials, fps=learn_fps)
        except Exception:
            log.exception("LearningEngine failed")
            print("  ⚠️  LearningEngine завершился ошибкой — адаптация не посчитана.")

        if learning_features is None:
            print("  ℹ️  K и learning_rate не считаются: нужно минимум 2 пригодные попытки ОДНОЙ руки.")
            learning_features = {'status': 'insufficient_data', 'per_hand': {},
                                 'adaptation_coefficient_K': None, 'learning_rate': None,
                                 'between_trial_variability': None,
                                 'within_trial_variability': None,
                                 'stability_index': None}
        else:
            learning_features = dict(learning_features, status='ok')

        # ---- Профиль ----
        usable = [t for t in all_trial_metrics if t.get('eligibility', {}).get('kinematics')]
        profile = {
            'subject': subject_name,
            'total_videos': len(video_paths),
            'total_attempts': len(all_trial_metrics),
            'skipped_attempts': skipped,
            'tremor': tremor_features,
            'learning': learning_features,
            'motor_profile': {
                'n_trials_used': len(usable),
                'units': 'frame_heights_per_s (2D, не физические единицы)',
                'mean_velocity_across_attempts': _mean_or_none(
                    [t.get('mean_velocity_all_landmarks') for t in usable]),
                'mean_jerk_across_attempts': _mean_or_none(
                    [t.get('mean_jerk_all_landmarks') for t in usable]),
                'mean_trajectory_entropy': _mean_or_none(
                    [t.get('trajectory_entropy') for t in usable]),
                'adaptation_K': learning_features.get('adaptation_coefficient_K'),
                'learning_rate': learning_features.get('learning_rate'),
                'stability_index': learning_features.get('stability_index'),
            },
            'attempts': all_trial_metrics,
            'per_hand_learning': learning_features.get('per_hand', {}),
            'raw_data': raw_data,
        }

        # ---- Measurement Confidence ----
        fps_by_idx = {i: fps for i, fps in enumerate(video_fps)}
        confirmed_by_idx = {
            i: bool(df.attrs.get('timeline', {}).get('confirmed', False))
            for i, df in enumerate(all_dfs)
        }
        profile['measurement_confidence'] = MeasurementConfidenceEngine.evaluate_session(
            all_trial_metrics, fps_by_idx, confirmed_by_idx)

        # ---- Отчёт качества ----
        qualities = {}
        print("\n" + "-" * 60)
        for vp, df, attempts, trials in zip(video_paths, all_dfs, all_attempts, per_video_trials):
            if df.empty:
                continue
            try:
                from data_quality_engine import build_video_quality, format_quality_report
                q = build_video_quality(df, attempts, trials)
                qualities[vp] = q
                print(format_quality_report(os.path.basename(vp), q))
            except ImportError:
                print(f"  ⚠️  data_quality_engine не найден — отчёт качества пропущен для {vp}")

        profile['data_quality'] = qualities

        if out_dir:
            self._save(out_dir, subject_name, video_paths, all_dfs, all_attempts, qualities, profile)

        return profile

    # ------------------------------------------------------------------
    @staticmethod
    def _save(out_dir, subject, video_paths, dfs, attempts, qualities, profile):
        base = Path(out_dir) / str(subject)
        base.mkdir(parents=True, exist_ok=True)

        for vp, df, att in zip(video_paths, dfs, attempts):
            if df.empty:
                continue
            stem = Path(vp).stem
            df.to_csv(base / f'{stem}_raw_landmarks.csv', index=False)
            if att:
                import pandas as pd
                pd.DataFrame(att).to_csv(base / f'{stem}_attempt_events.csv', index=False)
            if vp in qualities:
                (base / f'{stem}_data_quality.json').write_text(
                    json.dumps(_json_safe(qualities[vp]), ensure_ascii=False, indent=2),
                    encoding='utf-8')

        slim = {k: v for k, v in profile.items() if k != 'raw_data'}
        slim['attempts'] = [{k: v for k, v in t.items()
                             if not k.endswith('_timeseries') and k != 'wrist_tremor_segments'}
                            for t in profile['attempts']]
        (base / 'analysis_report.json').write_text(
            json.dumps(_json_safe(slim), ensure_ascii=False, indent=2), encoding='utf-8')

        print(f"\n  💾 Результаты сохранены: {base}")