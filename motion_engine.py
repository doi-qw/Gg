import os
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
import sys

os.environ['GLOG_minloglevel'] = '2'
os.environ['GLOG_logtostderr'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class MotionEngine:
    def __init__(self, model_path=None):
        print("  Инициализация MediaPipe (Tasks API)...")

        if model_path is None:
            model_path = "hand_landmarker.task"
            if not os.path.exists(model_path):
                print("  Скачиваю модель Hand Landmarker...")
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                try:
                    urllib.request.urlretrieve(url, model_path)
                    print("  Модель загружена.")
                except Exception as e:
                    print(f"  ❌ Ошибка скачивания: {e}")
                    print("  Скачай модель вручную с:")
                    print("  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
                    sys.exit(1)

        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            if file_size < 1024 * 1024:
                print(f"  ❌ Файл модели слишком маленький. Перекачиваю...")
                os.remove(model_path)
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, model_path)
                print("  Модель загружена заново.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        hand_options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)

        pose_model_path = "pose_landmarker.task"
        if not os.path.exists(pose_model_path):
            print("  Скачиваю модель Pose Landmarker...")
            url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
            try:
                urllib.request.urlretrieve(url, pose_model_path)
                print("  Модель позы загружена.")
            except Exception:
                print("  Без позы (только руки).")
                pose_model_path = None

        if pose_model_path and os.path.exists(pose_model_path):
            pose_base_options = python.BaseOptions(model_asset_path=pose_model_path)
            pose_options = vision.PoseLandmarkerOptions(
                base_options=pose_base_options,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3
            )
            self.pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
        else:
            self.pose_detector = None

        print("  MediaPipe инициализирован")

    def process_video(self, video_path, real_fps=None, output_csv=None,
                       expected_attempts=None, single_attempt=True):
        """
        Извлекает координаты рук и позы из видео.

        single_attempt: True (по умолчанию) — для видео, которые ты уже
            вручную обрезал под РОВНО одну попытку (рука на столе почти
            у кружки -> кружка поставлена обратно). В этом режиме мы не
            гадаем циклы эвристикой, а берём весь диапазон реальных
            данных как одну попытку и определяем активную руку по
            амплитуде движения. Поставь False, если в видео несколько
            попыток подряд и им пока не занимался ручной нарезкой.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  ❌ Ошибка: не могу открыть видео {video_path}")
            return pd.DataFrame(), []

        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if real_fps is not None and real_fps > 0:
            fps = real_fps
            print(f"  Использую реальный FPS: {fps} (замедление {video_fps/fps:.1f}x)")
        else:
            fps = video_fps if video_fps > 0 else 30
            print(f"  Использую FPS видео: {fps:.2f}")

        data = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = frame_idx / fps

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_results = self.hand_detector.detect(mp_image)
            hand_landmarks = {}

            if hand_results.hand_landmarks:
                for hand_idx, (hand_landmark, handedness) in enumerate(
                    zip(hand_results.hand_landmarks, hand_results.handedness)
                ):
                    hand_label = handedness[0].category_name.lower()
                    hand_side = 0 if hand_label == 'left' else 1

                    for i, lm in enumerate(hand_landmark):
                        suffix = f'_{hand_side}'
                        hand_landmarks[f'x_{i}{suffix}'] = lm.x
                        hand_landmarks[f'y_{i}{suffix}'] = lm.y
                        hand_landmarks[f'z_{i}{suffix}'] = lm.z

            pose_landmarks = {}
            if self.pose_detector is not None:
                try:
                    pose_results = self.pose_detector.detect(mp_image)
                    if pose_results.pose_landmarks:
                        landmarks = pose_results.pose_landmarks[0]
                        pose_indices = {
                            'shoulder_l': 11, 'shoulder_r': 12,
                            'elbow_l': 13, 'elbow_r': 14,
                            'wrist_l': 15, 'wrist_r': 16,
                            'head': 0
                        }
                        for name, idx in pose_indices.items():
                            lm = landmarks[idx]
                            pose_landmarks[f'{name}_x'] = lm.x
                            pose_landmarks[f'{name}_y'] = lm.y
                            pose_landmarks[f'{name}_z'] = lm.z
                except Exception:
                    pass

            row = {'frame': frame_idx, 'timestamp': timestamp}
            row.update(hand_landmarks)
            row.update(pose_landmarks)
            data.append(row)

            frame_idx += 1

        cap.release()

        df = pd.DataFrame(data)

        if single_attempt:
            attempts = self._whole_video_as_single_attempt(df, fps)
        else:
            attempts = self.detect_attempts(df, fps=fps)

        print(f"  Обнаружено попыток: {len(attempts)}")
        if expected_attempts is not None and len(attempts) != expected_attempts:
            print(f"  ⚠️  ВНИМАНИЕ: ожидалось {expected_attempts} попыток, "
                  f"обнаружено {len(attempts)}.")
            for a in attempts:
                print(f"      hand={a['hand_side']} "
                      f"{a['start_time']:.2f}s -> {a['end_time']:.2f}s "
                      f"(длительность {a['duration']:.2f}s)")

        if output_csv:
            df.to_csv(output_csv, index=False)
            if attempts:
                attempts_df = pd.DataFrame(attempts)
                attempts_df.to_csv(output_csv.replace('.csv', '_attempts.csv'), index=False)

        return df, attempts

    # ------------------------------------------------------------------
    # РЕЖИМ 1: видео уже вручную обрезано под одну попытку
    # ------------------------------------------------------------------

    @staticmethod
    def _whole_video_as_single_attempt(df, fps):
        """
        Не угадываем циклы эвристикой — берём весь диапазон реальных
        данных как одну попытку. Активная рука определяется по амплитуде
        движения запястья через POSE-модель (wrist_l_y/wrist_r_y), она
        присутствует в ~98% кадров против 30-40% у модели пальцев, так
        что на неё можно полагаться для грубого определения "какая рука
        двигалась".
        """
        best_hand = None
        best_amplitude = -1
        best_range = None

        for hand_side, col in [(0, 'wrist_l_y'), (1, 'wrist_r_y')]:
            if col not in df.columns:
                continue
            y = df[col].values
            valid_idx = np.where(~np.isnan(y))[0]
            if len(valid_idx) < 10:
                continue
            y_valid = y[valid_idx]
            amplitude = float(np.nanmax(y_valid) - np.nanmin(y_valid))
            if amplitude > best_amplitude:
                best_amplitude = amplitude
                best_hand = hand_side
                best_range = (int(valid_idx[0]), int(valid_idx[-1]))

        if best_hand is None:
            # POSE-данных нет вообще — на крайний случай берём весь df
            # и руку 0, лучше отдать что-то, чем ничего, но это стоит
            # заметить в логах.
            if len(df) < 5:
                return []
            print("  ⚠️  Нет данных pose-запястий — беру весь клип как "
                  "попытку для руки 0 (менее надёжно, стоит проверить видео).")
            best_hand = 0
            best_range = (0, len(df) - 1)

        start, end = best_range
        if end <= start:
            return []

        duration = (end - start) / fps
        return [{
            'start_frame': start,
            'end_frame': end,
            'start_time': float(df.iloc[start]['timestamp']),
            'end_time': float(df.iloc[end]['timestamp']),
            'hand_side': best_hand,
            'duration': float(duration)
        }]

    # ------------------------------------------------------------------
    # РЕЖИМ 2: видео с несколькими попытками подряд (не разрезано вручную)
    # ------------------------------------------------------------------

    def detect_attempts(self, df, fps=60, merge_gap_sec=0.6,
                         min_cycle_duration=0.4, min_amplitude=0.1):
        """
        Определяет попытки для обеих рук через POSE-запястья (надёжный
        сигнал, ~98% присутствия), а не через модель пальцев (30-40%
        присутствия, рвётся на кусках из-за окклюзии столом/самой
        чашкой). Используй этот режим (single_attempt=False), если видео
        ещё НЕ нарезано вручную по одной попытке на файл.
        """
        all_attempts = []

        for hand_side, col in [(0, 'wrist_l_y'), (1, 'wrist_r_y')]:
            if col not in df.columns:
                continue
            attempts = self._detect_single_hand_attempts(
                df, hand_side, col, fps=fps, merge_gap_sec=merge_gap_sec,
                min_cycle_duration=min_cycle_duration,
                min_amplitude=min_amplitude
            )
            all_attempts.extend(attempts)

        all_attempts.sort(key=lambda x: x['start_frame'])
        return all_attempts

    @staticmethod
    def _merge_presence_segments(present_mask, merge_gap_frames):
        transitions = np.diff(present_mask.astype(int))
        raw_segments = []
        start = None

        if present_mask[0]:
            start = 0

        for i, trans in enumerate(transitions):
            if trans == 1:
                start = i + 1
            elif trans == -1 and start is not None:
                raw_segments.append((start, i + 1))
                start = None

        if start is not None:
            raw_segments.append((start, len(present_mask) - 1))

        if not raw_segments:
            return []

        merged = [list(raw_segments[0])]
        for seg_start, seg_end in raw_segments[1:]:
            if seg_start - merged[-1][1] <= merge_gap_frames:
                merged[-1][1] = seg_end
            else:
                merged.append([seg_start, seg_end])

        return [tuple(s) for s in merged]

    def _detect_single_hand_attempts(self, df, hand_side, y_col, fps=60,
                                      merge_gap_sec=0.6,
                                      min_cycle_duration=0.4,
                                      min_amplitude=0.1):
        from scipy.signal import find_peaks

        try:
            from scipy.signal import savgol_filter
            has_savgol = True
        except ImportError:
            has_savgol = False

        if y_col not in df.columns:
            return []

        y_full = df[y_col].values
        present = ~np.isnan(y_full)
        if not present.any():
            return []

        merge_gap_frames = max(int(merge_gap_sec * fps), 1)
        segments = self._merge_presence_segments(present, merge_gap_frames)
        segments = [(s, e) for s, e in segments if e - s > 20]

        if not segments:
            return []

        attempts = []

        for start, end in segments:
            y_vals = y_full[start:end]
            if np.sum(~np.isnan(y_vals)) < 15:
                continue

            y_interp = pd.Series(y_vals).interpolate(limit_direction='both').values

            if has_savgol and len(y_interp) > 20:
                window = min(21, (len(y_interp) // 2) * 2 + 1)
                if window >= 5:
                    y_smooth = savgol_filter(y_interp, window, 3)
                else:
                    y_smooth = y_interp
            else:
                y_smooth = y_interp

            y_min, y_max = np.nanmin(y_smooth), np.nanmax(y_smooth)
            y_range = y_max - y_min
            if y_range < 1e-6:
                continue

            y_norm = (y_smooth - y_min) / y_range
            raised = 1 - y_norm  # меньший y (выше в кадре) = рука поднята

            min_distance = max(int(min_cycle_duration * fps / 2), 5)
            peaks, _ = find_peaks(raised, distance=min_distance,
                                   prominence=min_amplitude)

            if len(peaks) == 0:
                continue

            troughs, _ = find_peaks(-raised, distance=min_distance)
            boundaries = np.sort(np.concatenate(([0], troughs, [len(raised) - 1])))

            for p in peaks:
                left_candidates = boundaries[boundaries <= p]
                right_candidates = boundaries[boundaries >= p]
                left = int(left_candidates[-1]) if len(left_candidates) else 0
                right = int(right_candidates[0]) if len(right_candidates) else len(raised) - 1

                a_start = start + left
                a_end = min(start + right, len(df) - 1)

                if a_end <= a_start:
                    continue

                duration = (a_end - a_start) / fps
                if duration < min_cycle_duration:
                    continue

                attempts.append({
                    'start_frame': int(a_start),
                    'end_frame': int(a_end),
                    'start_time': float(df.iloc[a_start]['timestamp']),
                    'end_time': float(df.iloc[a_end]['timestamp']),
                    'hand_side': hand_side,
                    'duration': float(duration)
                })

        attempts.sort(key=lambda x: x['start_frame'])
        deduped = []
        for a in attempts:
            if deduped and a['start_frame'] < deduped[-1]['end_frame']:
                if a['duration'] > deduped[-1]['duration']:
                    deduped[-1] = a
            else:
                deduped.append(a)

        return deduped


