import numpy as np
from motion_engine import MotionEngine
from biomechanics_engine import BiomechanicsEngine
from tremor_engine import TremorEngine
from learning_engine import LearningEngine


class DiagnosticReporter:
    def generate_report(self, video_paths, subject_name, real_fps=None,
                         expected_attempts=None, single_attempt=True):
        """
        Полный пайплайн анализа.

        video_paths: список видео В ХРОНОЛОГИЧЕСКОМ ПОРЯДКЕ (важно для
            K и learning_rate — они сравнивают первую попытку со второй).
        single_attempt: True, если каждый файл в video_paths уже вручную
            обрезан под ровно одну попытку (см. motion_engine.py).
        """
        print(f"\n{'='*60}")
        print(f"Анализ: {subject_name}")
        print(f"Видео: {len(video_paths)} файлов")
        print(f"{'='*60}\n")

        fps = real_fps or 60

        motion_engine = MotionEngine()
        all_dfs = []
        all_attempts = []

        for i, video_path in enumerate(video_paths):
            print(f"Обработка видео {i+1}/{len(video_paths)}: {video_path}")
            expected = None
            if expected_attempts is not None and i < len(expected_attempts):
                expected = expected_attempts[i]

            df, attempts = motion_engine.process_video(
                video_path, real_fps=fps, expected_attempts=expected,
                single_attempt=single_attempt
            )
            all_dfs.append(df)
            all_attempts.append(attempts)
            # запоминаем, из какого файла пришла каждая попытка — нужно
            # для разбивки в выводе по каждой попытке отдельно
            for a in attempts:
                a['source_video'] = video_path

        biomech = BiomechanicsEngine()
        all_trial_metrics = []

        for df, attempts in zip(all_dfs, all_attempts):
            if not attempts:
                print("  ⚠️  Попытки не обнаружены для этого видео — пропускаю.")
                continue
            metrics = biomech.extract_metrics(df, attempts, fps=fps)
            for m, a in zip(metrics, attempts):
                m['source_video'] = a.get('source_video', '')
            all_trial_metrics.extend(metrics)

        # --- Tremor Engine ---
        # ВАЖНО: раньше сюда передавался список СРЕДНИХ скоростей по
        # попыткам (например, [0.38] при одной попытке) — а тремор-анализу
        # нужен минимум 64 отсчёта РЕАЛЬНОГО временного ряда скорости,
        # иначе extract_tremor_features молча возвращает одни нули.
        # Теперь берём настоящий покадровый ряд скорости запястья внутри
        # каждой попытки (сотни точек при 240 fps).
        tremor_engine = TremorEngine(fs=fps)
        per_attempt_tremor = []

        for trial in all_trial_metrics:
            ts = trial.get('wrist_velocity_timeseries', [])
            if len(ts) >= 64:
                feats = tremor_engine.extract_tremor_features(np.array(ts))
                # сохраняем тремор конкретно этой попытки в неё саму —
                # чтобы можно было напечатать разбивку по каждой попытке,
                # а не только общее число
                trial['tremor'] = feats
                per_attempt_tremor.append(feats)
            else:
                trial['tremor'] = None
                print(f"  ⚠️  Попытка {trial.get('attempt_id')}: только {len(ts)} "
                      f"отсчётов скорости (<64) — тремор для неё не считается, "
                      f"попытка слишком короткая для этого анализа.")

        if per_attempt_tremor:
            # ВАЖНО: tremor_ratio пересчитывается из УСРЕДНЁННЫХ мощностей,
            # а не усредняется как готовое отношение по каждой попытке —
            # иначе одна попытка с околонулевой мощностью в знаменателе
            # (типичный шум при коротком сигнале) даёт аномально огромное
            # отношение именно у себя, и это одно число утаскивает среднее
            # по всем попыткам далеко от реальности (то же самое, что было
            # с jerk и с доминирующей частотой раньше).
            avg_power_phys = float(np.mean([f['power_physiological'] for f in per_attempt_tremor]))
            avg_power_park = float(np.mean([f['power_parkinsonian'] for f in per_attempt_tremor]))
            tremor_features = {
                'dominant_frequency': float(np.mean([f['dominant_frequency'] for f in per_attempt_tremor])),
                'power_physiological': avg_power_phys,
                'power_parkinsonian': avg_power_park,
                'amplitude_physiological': float(np.mean([f['amplitude_physiological'] for f in per_attempt_tremor])),
                'amplitude_parkinsonian': float(np.mean([f['amplitude_parkinsonian'] for f in per_attempt_tremor])),
                'tremor_ratio': avg_power_park / (avg_power_phys + 1e-6)
            }

            # Если у отдельной попытки отношение сильно (в разы) отличается
            # от отношения по усреднённым мощностям — это красный флаг,
            # стоит явно предупредить, а не молча прятать в среднем.
            for i, f in enumerate(per_attempt_tremor):
                if f['tremor_ratio'] > 3 * tremor_features['tremor_ratio'] and f['tremor_ratio'] > 3:
                    print(f"  ⚠️  У попытки с индексом {i} отношение тремора "
                          f"аномально высокое ({f['tremor_ratio']:.2f}) по сравнению "
                          f"с остальными — вероятно, мощность 'нормального' "
                          f"диапазона у неё почти нулевая (шум/короткий сигнал), "
                          f"стоит проверить эту попытку отдельно.")
        else:
            tremor_features = {
                'dominant_frequency': 0,
                'power_physiological': 0,
                'power_parkinsonian': 0,
                'amplitude_physiological': 0,
                'amplitude_parkinsonian': 0,
                'tremor_ratio': 0
            }

        # --- Learning Engine ---
        learning_engine = LearningEngine()
        learning_features = learning_engine.analyze_session(all_trial_metrics, fps=fps)

        if learning_features is None:
            print("  ℹ️  K и learning_rate не считаются: нужно минимум 2 "
                  "попытки ОДНОЙ И ТОЙ ЖЕ РУКИ с валидными данными "
                  "(сейчас меньше). Это не ошибка — просто подай видео "
                  "первой и второй попытки каждой руки вместе.")
            learning_features = {
                'per_hand': {},
                'adaptation_coefficient_K': 0,
                'learning_rate': 0,
                'between_trial_variability': 0,
                'within_trial_variability': 0,
                'stability_index': 0
            }

        mean_vel = np.mean([t.get('mean_velocity_all_landmarks', 0) for t in all_trial_metrics]) if all_trial_metrics else 0
        mean_jerk = np.mean([t.get('mean_jerk_all_landmarks', 0) for t in all_trial_metrics]) if all_trial_metrics else 0
        mean_entropy = np.mean([t.get('trajectory_entropy', 0) for t in all_trial_metrics]) if all_trial_metrics else 0

        profile = {
            'subject': subject_name,
            'total_videos': len(video_paths),
            'total_attempts': len(all_trial_metrics),
            'tremor': tremor_features,
            'learning': learning_features,
            'motor_profile': {
                'mean_velocity_across_attempts': mean_vel,
                'mean_jerk_across_attempts': mean_jerk,
                'mean_trajectory_entropy': mean_entropy,
                'adaptation_K': learning_features.get('adaptation_coefficient_K', 0),
                'learning_rate': learning_features.get('learning_rate', 0),
                'stability_index': learning_features.get('stability_index', 0)
            },
            'attempts': all_trial_metrics,
            'per_hand_learning': learning_features.get('per_hand', {})
        }

        return profile
