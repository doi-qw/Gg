"""
motion_engine.py (v3.1) — ЧЕСТНОЕ ИЗВЛЕЧЕНИЕ КООРДИНАТ
Принципы:
1. Сырые координаты MediaPipe НИКОГДА не перезаписываются. Очистка = отдельные флаги/маски.
2. Никакой интерполяции сетки, никакого reverse-слияния. Пропуск остаётся пропуском.
3. Сопоставление рук — глобальное (венгерский алгоритм) + HandTrack со статусами и явной «неуверенностью».
4. Время — реальные метки кадров; FPS файла и FPS съёмки различаются.
5. Все расстояния — в единой изотропной системе (x*aspect, y), «высоты кадра».
6. Кэш учитывает FPS, effort, версии, параметры.
7. Ошибки MediaPipe не глотаются: логируются и считаются.
8. Соглашение об индексах: start_frame — ВКЛЮЧИТЕЛЬНО, end_frame — ИСКЛЮЧИТЕЛЬНО.
9. Сторона руки: 0 = ЛЕВАЯ рука испытуемого, 1 = ПРАВАЯ (анатомически, как Pose 15/16).
"""
import os
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('GLOG_logtostderr', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import cv2
import json
import pickle
import hashlib
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import mediapipe as mp
from scipy.optimize import linear_sum_assignment
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from biomechanics_engine import BiomechanicsEngine, V_MAX

RunningMode = vision.RunningMode
log = logging.getLogger('motor.motion')

PIPELINE_VERSION = '3.1.0'
CACHE_SCHEMA = 3

HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
POSE_FULL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
POSE_LITE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

# ------------------------------------------------------------------
# ПАРАМЕТРЫ ПРИВЯЗКИ. Все расстояния — в высотах кадра (изотропно!).
# ------------------------------------------------------------------
POSE_VIS_MIN = 0.30
POSE_GATE = 0.20
LAST_GATE_BASE = 0.10
LAST_GATE_PER_SEC = 3.0
LAST_GATE_MAX = 0.35
LAST_TTL_SEC = 1.0
LABEL_MISMATCH_PENALTY = 0.15     # handedness — слабый приоритет, а не истина
UNCERTAIN_BASE_COST = 2.0         # назначение вне ворот (только по handedness) -> UNCERTAIN
DUPLICATE_WRIST_DIST = 0.03
ROI_MIN_PX = 48
ROI_TARGET_PX = 384

# Параметры проверки сетки (кадровые флаги)
SCALE_MIN_REL = 0.4
SCALE_MAX_REL = 2.0
SPREAD_MAX_REL = 3.0

# ------------------------------------------------------------------
# Источник координат (оставлены старые коды для совместимости с оверлеем)
# ------------------------------------------------------------------
SRC_NONE       = 0
SRC_FULL       = 1   # полнокадровый VIDEO-трекер
SRC_ROI        = 2   # кроп без обработки
SRC_ROI_CLAHE  = 3
SRC_ROI_GAMMA  = 4
SRC_ROI_SHARP  = 5
SRC_REVERSE    = 6   # НЕ ИСПОЛЬЗУЕТСЯ в v3.1 (reverse pass отключён)
SRC_ESTIMATED  = 7   # НЕ ИСПОЛЬЗУЕТСЯ в v3.1 (интерполяция запрещена)
ROI_SOURCES = (SRC_ROI, SRC_ROI_CLAHE, SRC_ROI_GAMMA, SRC_ROI_SHARP)

# Статусы HandTrack
ST_NONE, ST_TRACKED, ST_UNCERTAIN, ST_OCCLUDED, ST_LOST, ST_REACQUIRED, ST_INVALID = range(7)
STATUS_NAMES = {
    ST_NONE: 'NONE', ST_TRACKED: 'TRACKED', ST_UNCERTAIN: 'UNCERTAIN',
    ST_OCCLUDED: 'OCCLUDED', ST_LOST: 'LOST', ST_REACQUIRED: 'REACQUIRED',
    ST_INVALID: 'INVALID'
}
MEASURABLE_STATUSES = (ST_TRACKED, ST_REACQUIRED)

# Причины кадровой отбраковки (reject_{side})
REJ_OK, REJ_SCALE, REJ_SPREAD, REJ_JUMP, REJ_NONFINITE = 0, 1, 2, 3, 4
REJ_NAMES = {0: 'ok', 1: 'scale', 2: 'spread', 3: 'jump', 4: 'nonfinite'}

# Ступени ROI: (имя, множитель окна, CLAHE, gamma, код источника)
ROI_STEPS_NORMAL = [('base', 1.0, False, False, SRC_ROI)]
ROI_STEPS_MAX = [
    ('base',       1.0, False, False, SRC_ROI),
    ('clahe',      1.0, True,  False, SRC_ROI_CLAHE),
    ('gamma',      1.0, False, True,  SRC_ROI_GAMMA),
    ('sharp',      1.0, False, False, SRC_ROI_SHARP),
    ('scale_up',   1.5, False, False, SRC_ROI),
    ('scale_down', 0.7, False, False, SRC_ROI),
]

CACHE_DIR = Path('.cache')

class ModelError(RuntimeError):
    pass

def _fingerprint_file(path, head=1 << 20):
    """Быстрый отпечаток: размер + sha1 трёх кусков (начало, середина, конец)."""
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, 'rb') as f:
        for pos in (0, max(0, size // 2 - head // 2), max(0, size - head)):
            f.seek(pos)
            h.update(f.read(head))
    return f"{size}:{h.hexdigest()[:16]}"

def _ensure_model(path, url):
    """Скачивает модель, если её нет или она явно битая (<1 МБ)."""
    if os.path.exists(path) and os.path.getsize(path) < 1024 * 1024:
        os.remove(path)
    if not os.path.exists(path):
        print(f"  Скачиваю {os.path.basename(path)}...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            log.error("Не удалось скачать %s: %s", path, e)
            if os.path.exists(path):
                os.remove(path)
            return False
    if os.path.getsize(path) < 1024 * 1024:
        os.remove(path)
        return False
    return os.path.exists(path)

def _dist(a, b, aspect):
    """Изотропное расстояние (в высотах кадра) между нормированными точками (x,y)."""
    return float(np.hypot((a[0] - b[0]) * aspect, a[1] - b[1]))

# ======================================================================
# HandTrack
# ======================================================================
@dataclass
class HandTrack:
    side: int
    status: int = ST_NONE
    last_wrist: tuple = None          # последний НАДЁЖНЫЙ (TRACKED/REACQUIRED) центр
    prev_wrist: tuple = None
    last_landmarks: np.ndarray = None
    last_t: float = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))   # норм.ед./с
    consecutive_missing: int = 0      # кадров без НАДЁЖНОГО наблюдения подряд
    detection_confidence: float = 0.0
    association_confidence: float = 0.0
    reacquisitions: int = 0
    uncertain_events: int = 0

    def fresh(self, t):
        return self.last_t is not None and (t - self.last_t) <= LAST_TTL_SEC

    def predict(self, t):
        """Прогноз запястья на момент t по последней скорости (ограничен LAST_GATE_MAX)."""
        if self.last_wrist is None:
            return None
        dt = max(0.0, t - self.last_t)
        p = np.array(self.last_wrist) + self.velocity * min(dt, LAST_TTL_SEC)
        return (float(np.clip(p[0], 0, 1)), float(np.clip(p[1], 0, 1)))

    def gate(self, t):
        gap = max(0.0, t - self.last_t) if self.last_t is not None else 0.0
        return min(LAST_GATE_MAX, LAST_GATE_BASE + LAST_GATE_PER_SEC * gap)

    def update(self, arr, t, conf_assoc):
        w = (float(arr[0, 0]), float(arr[0, 1]))
        if self.last_wrist is not None and self.last_t is not None and t > self.last_t:
            v = (np.array(w) - np.array(self.last_wrist)) / (t - self.last_t)
            sp = float(np.hypot(*v))
            if sp > V_MAX:                      # нефизичная скорость не должна раздувать прогноз
                v = v * (V_MAX / sp)
            self.velocity = 0.5 * self.velocity + 0.5 * v
        self.prev_wrist, self.last_wrist = self.last_wrist, w
        self.last_landmarks, self.last_t = arr, t
        self.consecutive_missing = 0
        self.association_confidence = conf_assoc

    def missing_status(self, t):
        if self.last_t is None:
            return ST_NONE
        return ST_OCCLUDED if (t - self.last_t) <= LAST_TTL_SEC else ST_LOST

# ======================================================================
# MotionEngine
# ======================================================================
class MotionEngine:
    def __init__(self, model_path=None, effort='normal', swap_handedness=True, use_cache=True, enable_reverse=False):
        """
        effort: 'fast'   — только полнокадровый VIDEO-трекер
                'normal' — + ROI без обработки изображения (только при потере руки и надёжном треке)
                'max'    — + ROI-лестница (CLAHE/Gamma/Sharp/масштабы). Каждая ступень помечена в hand_src.
        swap_handedness: MediaPipe считает вход зеркальным (selfie). Для НЕзеркального видео
                         метка 'Left' относится к ПРАВОЙ руке испытуемого. True = применить перестановку.
        enable_reverse: reverse pass отключён по рекомендации аудита (не валидирован).
        """
        self.effort = effort
        self.swap_handedness = swap_handedness
        self.use_cache = use_cache
        self.roi_detector = None
        self.stats = {}

        print(f"  Инициализация MediaPipe (effort={effort})...")
        if enable_reverse:
            print("  ⚠️  Reverse pass в v3.1 отключён (не валидирован на размеченных кадрах). Игнорируется.")

        model_path = model_path or "hand_landmarker.task"
        if not _ensure_model(model_path, HAND_URL):
            raise ModelError(f"Нет модели руки '{model_path}'. Скачай вручную: {HAND_URL}")
        self.hand_model_path = model_path

        self.pose_model_path = None
        if _ensure_model("pose_landmarker_full.task", POSE_FULL_URL):
            self.pose_model_path = "pose_landmarker_full.task"
        elif _ensure_model("pose_landmarker_lite.task", POSE_LITE_URL):
            self.pose_model_path = "pose_landmarker_lite.task"
        else:
            log.warning("Pose-модель недоступна: идентичность рук будет опираться на трек и handedness.")
            print("  ⚠️  Без Pose: идентичность рук менее надёжна.")

        if effort != 'fast':
            self.roi_detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=self.hand_model_path),
                running_mode=RunningMode.IMAGE, num_hands=1,
                min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25,
                min_tracking_confidence=0.25))

        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._last_step = {0: 'base', 1: 'base'}      # память успешной ступени — по рукам отдельно

        self.model_info = {
            'hand_model': _fingerprint_file(self.hand_model_path),
            'pose_model': _fingerprint_file(self.pose_model_path) if self.pose_model_path else None,
            'mediapipe': getattr(mp, '__version__', '?'),
        }
        print("  MediaPipe инициализирован")

    # --- ресурсы ---
    def close(self):
        if self.roi_detector is not None:
            try:
                self.roi_detector.close()
            finally:
                self.roi_detector = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------
    def _make_video_detectors(self):
        hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=self.hand_model_path),
            running_mode=RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.30,
            min_tracking_confidence=0.30))
        pose = None
        if self.pose_model_path:
            pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=self.pose_model_path),
                running_mode=RunningMode.VIDEO,
                min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3))
        return hand, pose

    def _err(self, kind, exc, frame_idx, ts_ms):
        """Не глотаем ошибки: считаем и логируем (первые 5 — с трассировкой)."""
        n = self.stats['errors'][kind] = self.stats['errors'].get(kind, 0) + 1
        msg = f"{kind} failed at frame={frame_idx} ts_ms={ts_ms}: {exc!r}"
        if n <= 5:
            log.exception(msg)
        elif n == 6:
            log.error("%s: дальнейшие ошибки этого типа логируются только счётчиком", kind)

    @staticmethod
    def _lm_to_array(landmarks):
        return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=float)

    # ------------------------------------------------------------------
    # СОПОСТАВЛЕНИЕ РУК (глобальное, венгерский алгоритм)
    # ------------------------------------------------------------------
    @staticmethod
    def _assign_hands(cands, anchors, aspect, pose_available=True):
        n = len(cands)
        if n == 0:
            return {}
        BIG = 1e6
        C = np.full((n, 2), BIG)
        meta = {}

        for ci, c in enumerate(cands):
            for s in (0, 1):
                label_ok = (c['label_side'] == s)
                pen = 0.0 if label_ok else LABEL_MISMATCH_PENALTY
                ancs = anchors.get(s, [])
                if ancs:
                    ds = [(_dist(c['wrist'], a['pos'], aspect) / a['gate'], a['kind']) for a in ancs]
                    best, kind = min(ds, key=lambda z: z[0])
                    if best <= 1.0:
                        C[ci, s] = best + pen
                        meta[(ci, s)] = (ST_TRACKED, float(np.clip(1 - 0.5 * best - (0.2 if not label_ok else 0), 0, 1)), kind)
                    elif label_ok:
                        C[ci, s] = UNCERTAIN_BASE_COST + best
                        meta[(ci, s)] = (ST_UNCERTAIN, 0.2, 'label_out_of_gate')
                else:
                    if not pose_available:
                        C[ci, s] = 1.0 + (0.0 if label_ok else 0.5)
                        meta[(ci, s)] = (ST_TRACKED, 0.5 if label_ok else 0.3, 'label_only')
                    else:
                        C[ci, s] = UNCERTAIN_BASE_COST + 0.5 + (0.0 if label_ok else 0.5)
                        meta[(ci, s)] = (ST_UNCERTAIN, 0.2 if label_ok else 0.1, 'label_no_anchor')

        rows, cols = linear_sum_assignment(C)
        out = {}
        for ci, s in zip(rows, cols):
            if C[ci, s] >= BIG:
                continue
            st, conf, basis = meta[(ci, s)]
            out[int(s)] = {'ci': int(ci), 'status': st, 'conf': conf, 'basis': basis, 'cost': float(C[ci, s])}

        # одна физическая рука не может занимать обе стороны
        if 0 in out and 1 in out:
            a, b = cands[out[0]['ci']]['wrist'], cands[out[1]['ci']]['wrist']
            if _dist(a, b, aspect) < DUPLICATE_WRIST_DIST:
                drop = 0 if out[0]['cost'] > out[1]['cost'] else 1
                del out[drop]
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_hand_mesh(arr, aspect, other_hand=None):
        if arr is None or arr.shape != (21, 3) or not np.isfinite(arr[:, :2]).all():
            return False
        iso = arr[:, :2] * np.array([aspect, 1.0])
        palm_len = np.hypot(*(iso[0] - iso[9]))
        if palm_len < 0.05 or palm_len > 0.5:
            return False
        spread = np.max(np.hypot(*(iso - iso[0]).T))
        if spread < 0.03 or spread > 0.6:
            return False
        if other_hand is not None:
            if _dist(arr[0, :2], other_hand[0, :2], aspect) < DUPLICATE_WRIST_DIST:
                return False
        return True

    # ------------------------------------------------------------------
    # ROI (только добор при потере руки; stateless IMAGE-режим)
    # ------------------------------------------------------------------
    def _roi_ladder(self, rgb, center, half_px, side, aspect, other_hand=None):
        H, W = rgb.shape[:2]
        cx, cy = center[0] * W, center[1] * H
        steps = list(ROI_STEPS_MAX if self.effort == 'max' else ROI_STEPS_NORMAL)
        last = self._last_step[side]
        for i, st in enumerate(steps):
            if st[0] == last and i > 0:
                steps.insert(0, steps.pop(i))
                break

        for name, mult, use_clahe, use_gamma, src_code in steps:
            x0 = int(max(0, cx - half_px * mult))
            x1 = int(min(W, cx + half_px * mult))
            y0 = int(max(0, cy - half_px * mult))
            y1 = int(min(H, cy + half_px * mult))
            cw, ch = x1 - x0, y1 - y0
            if cw < ROI_MIN_PX or ch < ROI_MIN_PX:
                continue

            crop = rgb[y0:y1, x0:x1]
            long_side = max(cw, ch)
            if long_side < ROI_TARGET_PX:
                k = ROI_TARGET_PX / long_side
                crop = cv2.resize(crop, (int(cw * k), int(ch * k)), interpolation=cv2.INTER_CUBIC)

            if use_clahe:
                lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
                lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
                crop = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            if use_gamma:
                crop = np.array(255 * (crop / 255.0) ** 0.7, dtype='uint8')
            if name == 'sharp':
                blurred = cv2.GaussianBlur(crop, (0, 0), 3)
                crop = cv2.addWeighted(crop, 1.5, blurred, -0.5, 0)

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
            res = self.roi_detector.detect(mp_img)
            if not res.hand_landmarks:
                continue

            arr = self._lm_to_array(res.hand_landmarks[0])
            arr[:, 0] = (x0 + arr[:, 0] * cw) / W
            arr[:, 1] = (y0 + arr[:, 1] * ch) / H
            # Z масштабируется пропорционально ширине кропа для сохранения относительной глубины
            arr[:, 2] *= cw / W

            if not self._validate_hand_mesh(arr, aspect, other_hand):
                continue

            self._last_step[side] = name
            return arr, src_code

        return None, SRC_NONE

    # ------------------------------------------------------------------
    # КАДРОВЫЕ ФЛАГИ
    # ------------------------------------------------------------------
    @staticmethod
    def flag_frames(arr, t, aspect, eligible):
        T = arr.shape[0]
        reason = np.zeros(T, dtype=np.int8)
        iso = arr[:, :, :2] * np.array([aspect, 1.0])
        finite = np.isfinite(iso).all(axis=(1, 2))
        reason[eligible & ~finite] = REJ_NONFINITE
        valid = eligible & finite
        if valid.sum() < 10:
            return reason

        w = iso[:, 0, :]
        scale = np.fmax(np.hypot(*(w - iso[:, 9, :]).T), np.hypot(*(iso[:, 5, :] - iso[:, 17, :]).T))
        med = np.median(scale[valid])
        if not np.isfinite(med) or med < 1e-6:
            return reason

        spread = np.full(T, np.nan)
        v = iso[valid]
        spread[valid] = np.max(np.hypot(v[:, :, 0] - v[:, [0], 0], v[:, :, 1] - v[:, [0], 1]), axis=1)

        with np.errstate(invalid='ignore', divide='ignore'):
            bad_scale = valid & ((scale < SCALE_MIN_REL * med) | (scale > SCALE_MAX_REL * med))
            bad_spread = valid & ~bad_scale & (spread / np.maximum(scale, 1e-6) > SPREAD_MAX_REL)

        reason[bad_scale] = REJ_SCALE
        reason[bad_spread] = REJ_SPREAD

        still = valid & (reason == REJ_OK)
        wx = np.where(still, iso[:, 0, 0], np.nan)
        wy = np.where(still, iso[:, 0, 1], np.nan)
        _, _, jmp = BiomechanicsEngine.reject_jumps(wx, wy, t, V_MAX)
        reason[jmp] = REJ_JUMP
        return reason

    @staticmethod
    def landmark_quality(arr, t, aspect, fps, hand_present):
        T = arr.shape[0]
        q = np.full((T, 21), np.nan)
        if hand_present.sum() < 5:
            return q

        iso = arr.copy()
        iso[:, :, 0] *= aspect
        tmp = iso.copy()
        tmp[~hand_present] = np.nan
        dev = BiomechanicsEngine.bone_relative_deviation(tmp, fps)

        from config import BONES, BONE_LOCAL_TOLERANCE
        dsum = np.zeros((T, 21))
        dcnt = np.zeros((T, 21))
        for b, (i, j) in enumerate(BONES):
            d = dev[:, b]
            ok = np.isfinite(d)
            for k in (i, j):
                dsum[ok, k] += d[ok]
                dcnt[ok, k] += 1

        with np.errstate(invalid='ignore', divide='ignore'):
            mean_dev = dsum / dcnt

        q_bone = np.where(dcnt > 0, np.clip(1 - mean_dev / (2 * BONE_LOCAL_TOLERANCE), 0, 1), 1.0)
        inb = ((iso[:, :, 0] >= 0) & (iso[:, :, 0] <= aspect) & (iso[:, :, 1] >= 0) & (iso[:, :, 1] <= 1))
        q_in = inb.astype(float)

        rel = iso[:, :, :2] - iso[:, [0], :2]
        palm = np.maximum(np.hypot(*(iso[:, 0, :2] - iso[:, 9, :2]).T), 1e-3)
        d_rel = np.full((T, 21), np.nan)
        d_rel[1:] = np.hypot(*(rel[1:] - rel[:-1]).transpose(2, 0, 1)) / palm[1:, None]
        q_tmp = np.where(np.isfinite(d_rel), np.clip(1 - d_rel / 0.5, 0, 1), 1.0)

        q = np.minimum(np.minimum(q_bone, q_in), q_tmp)
        q[~hand_present] = np.nan
        return q

    # ------------------------------------------------------------------
    # ВРЕМЕННАЯ ШКАЛА
    # ------------------------------------------------------------------
    @staticmethod
    def _build_timeline(pts_ms, T, file_fps, capture_fps, confirmed, dup_frames, header_frames):
        t_idx = np.arange(T) / capture_fps
        info = {
            'file_fps': float(file_fps), 'capture_fps': float(capture_fps), 'confirmed': bool(confirmed),
            'frames_read': int(T), 'frames_header': int(header_frames), 'duplicate_frames': int(dup_frames),
            'source': 'index/capture_fps', 'vfr': False, 'gap_frames': 0, 'warnings': []
        }
        t = t_idx
        pts = np.asarray(pts_ms, dtype=float)

        if len(pts) == T and T > 2 and np.all(np.isfinite(pts)) and np.all(np.diff(pts) > 0):
            t_pts = (pts - pts[0]) / 1000.0 * (file_fps / capture_fps)
            if np.max(np.abs(t_pts - t_idx)) > 1.5 / capture_fps:
                t = t_pts
                info.update(source='container_pts', vfr=True)
                info['warnings'].append('Метки кадров контейнера не равномерны (VFR?) — использованы они.')
            dts = np.diff(t)
            info['gap_frames'] = int(np.sum(dts > 2 * np.median(dts)))

        if header_frames and abs(header_frames - T) > 2:
            info['warnings'].append(f'Число кадров в заголовке ({header_frames}) != прочитано ({T}).')
        if dup_frames > 0.02 * T:
            info['warnings'].append(f'Много повторяющихся кадров: {dup_frames} из {T}.')
        if not confirmed:
            info['warnings'].append('FPS съёмки НЕ подтверждён (--fps не задан): использован FPS файла.')

        info['effective_fps'] = float((T - 1) / (t[-1] - t[0])) if T > 2 and t[-1] > t[0] else float(capture_fps)
        info['duration_sec'] = float(t[-1] - t[0] + 1 / capture_fps) if T else 0.0
        return t, info

    # ------------------------------------------------------------------
    # КЭШ
    # ------------------------------------------------------------------
    def _cache_meta(self, video_path, real_fps):
        params = dict(
            POSE_VIS_MIN=POSE_VIS_MIN, POSE_GATE=POSE_GATE, LAST_GATE_BASE=LAST_GATE_BASE,
            LAST_GATE_PER_SEC=LAST_GATE_PER_SEC, LAST_GATE_MAX=LAST_GATE_MAX, LAST_TTL_SEC=LAST_TTL_SEC,
            LABEL_MISMATCH_PENALTY=LABEL_MISMATCH_PENALTY, SCALE=(SCALE_MIN_REL, SCALE_MAX_REL, SPREAD_MAX_REL),
            V_MAX=V_MAX, ROI=(ROI_MIN_PX, ROI_TARGET_PX),
            steps=[s[0] for s in (ROI_STEPS_MAX if self.effort == 'max' else ROI_STEPS_NORMAL)]
        )
        return {
            'video': _fingerprint_file(video_path),
            'capture_fps_arg': None if real_fps is None else float(real_fps),
            'effort': self.effort,
            'swap_handedness': bool(self.swap_handedness),
            'pipeline_version': PIPELINE_VERSION,
            'schema': CACHE_SCHEMA,
            'models': self.model_info,
            'params': hashlib.md5(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest(),
        }

    def _cache_file(self, meta):
        return CACHE_DIR / (hashlib.md5(json.dumps(meta, sort_keys=True).encode()).hexdigest() + '.pkl')

    def _load_cache(self, meta):
        if not self.use_cache:
            return None
        f = self._cache_file(meta)
        if not f.exists():
            return None
        try:
            with open(f, 'rb') as fh:
                obj = pickle.load(fh)
            if obj.get('schema') == CACHE_SCHEMA and obj.get('meta') == meta and isinstance(obj.get('df'), pd.DataFrame):
                return obj['df']
            log.warning("Кэш %s несовместим — игнорирую", f)
        except Exception as e:
            log.warning("Кэш %s повреждён (%r) — игнорирую", f, e)
        return None

    def _save_cache(self, meta, df):
        if not self.use_cache:
            return
        CACHE_DIR.mkdir(exist_ok=True)
        try:
            with open(self._cache_file(meta), 'wb') as fh:
                pickle.dump({'schema': CACHE_SCHEMA, 'meta': meta, 'df': df}, fh)
        except Exception as e:
            log.warning("Не удалось сохранить кэш: %r", e)

    # ------------------------------------------------------------------
    # ОСНОВНОЙ ПРОХОД
    # ------------------------------------------------------------------
    def extract_landmarks(self, video_path, real_fps=None):
        """Только извлечение координат (с кэшем). Возвращает DataFrame или пустой DataFrame."""
        meta = self._cache_meta(video_path, real_fps)
        cached = self._load_cache(meta)
        if cached is not None:
            cached.attrs['from_cache'] = True
            print(f"  ✅ Загружено из кэша: {video_path}")
            return cached

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            log.error("Не могу открыть видео %s", video_path)
            print(f"  ❌ Не могу открыть видео {video_path}")
            return pd.DataFrame()

        file_fps = cap.get(cv2.CAP_PROP_FPS)
        header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not file_fps or file_fps <= 0:
            file_fps = 30.0
            log.warning("FPS файла неизвестен, принято 30")

        confirmed = real_fps is not None and real_fps > 0
        capture_fps = float(real_fps) if confirmed else float(file_fps)

        if confirmed:
            print(f"  FPS файла: {file_fps:.2f}; FPS съёмки (задан): {capture_fps:.2f} "
                  f"(замедление {capture_fps / file_fps:.2f}x)")
        else:
            print(f"  ⚠️  FPS съёмки не задан: беру FPS файла {file_fps:.2f}. Если это slow-motion — укажи --fps.")

        self.stats = {'errors': {}, 'label_agree': [0, 0], 'label_total': [0, 0]}
        hand_det, pose_det = self._make_video_detectors()
        pose_available = pose_det is not None

        tracks = {0: HandTrack(0), 1: HandTrack(1)}
        rec = {s: {'arr': [], 'src': [], 'status': [], 'conf': []} for s in (0, 1)}
        pose_rows, pts_ms = [], []
        names = {'shoulder_l': 11, 'shoulder_r': 12, 'elbow_l': 13, 'elbow_r': 14,
                 'wrist_l': 15, 'wrist_r': 16, 'head': 0}

        frame_idx, prev_ts = 0, -1
        W = H = 0
        dup_frames, prev_small = 0, None
        raw_full = {0: 0, 1: 0}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                pts_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                H, W = rgb.shape[:2]
                aspect = W / H
                t_now = frame_idx / capture_fps
                ts_ms = int(round(t_now * 1000.0))
                if ts_ms <= prev_ts:
                    ts_ms = prev_ts + 1
                prev_ts = ts_ms

                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                if prev_small is not None and float(np.mean(np.abs(small - prev_small))) < 0.05:
                    dup_frames += 1
                prev_small = small

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # ---- POSE (только ориентир) ----
                pose_row, pose_wrist, pose_elbow = {}, {0: None, 1: None}, {0: None, 1: None}
                if pose_det is not None:
                    try:
                        pr = pose_det.detect_for_video(mp_image, ts_ms)
                        if pr.pose_landmarks:
                            lms = pr.pose_landmarks[0]
                            for name, idx in names.items():
                                lm = lms[idx]
                                pose_row[f'{name}_x'], pose_row[f'{name}_y'], pose_row[f'{name}_z'] = lm.x, lm.y, lm.z
                                vis = getattr(lm, 'visibility', None)
                                pose_row[f'{name}_vis'] = 1.0 if vis is None else vis

                            for s, (wi, ei) in {0: (15, 13), 1: (16, 14)}.items():
                                vw = getattr(lms[wi], 'visibility', None)
                                ve = getattr(lms[ei], 'visibility', None)
                                if vw is None or vw >= POSE_VIS_MIN:
                                    pose_wrist[s] = (lms[wi].x, lms[wi].y)
                                if pose_wrist[s] is not None and (ve is None or ve >= POSE_VIS_MIN):
                                    pose_elbow[s] = (lms[ei].x, lms[ei].y)
                    except Exception as e:
                        self._err('pose', e, frame_idx, ts_ms)

                # ---- HAND (полный кадр) ----
                cands = []
                try:
                    hr = hand_det.detect_for_video(mp_image, ts_ms)
                    if hr.hand_landmarks:
                        for hlm, hd in zip(hr.hand_landmarks, hr.handedness):
                            arr = self._lm_to_array(hlm)
                            label_side = 0 if hd[0].category_name.lower() == 'left' else 1
                            if self.swap_handedness:
                                label_side = 1 - label_side
                            cands.append({
                                'arr': arr, 'wrist': (arr[0, 0], arr[0, 1]),
                                'label_side': label_side, 'score': float(hd[0].score)
                            })
                except Exception as e:
                    self._err('hand', e, frame_idx, ts_ms)

                # ---- якоря и глобальное сопоставление ----
                anchors = {0: [], 1: []}
                for s in (0, 1):
                    if pose_wrist[s] is not None:
                        anchors[s].append({'pos': pose_wrist[s], 'gate': POSE_GATE, 'kind': 'pose'})
                    tr = tracks[s]
                    if tr.fresh(t_now):
                        anchors[s].append({'pos': tr.predict(t_now), 'gate': tr.gate(t_now), 'kind': 'track'})

                assigned = self._assign_hands(cands, anchors, aspect, pose_available)

                cur = {0: None, 1: None}
                cur_src = {0: SRC_NONE, 1: SRC_NONE}
                cur_status = {0: ST_NONE, 1: ST_NONE}
                cur_conf = {0: 0.0, 1: 0.0}

                for s, a in assigned.items():
                    cur[s], cur_src[s] = cands[a['ci']]['arr'], SRC_FULL
                    cur_status[s], cur_conf[s] = a['status'], a['conf']
                    raw_full[s] += 1
                    if a['basis'] == 'pose':
                        self.stats['label_total'][s] += 1
                        self.stats['label_agree'][s] += int(cands[a['ci']]['label_side'] == s)

                # ---- ROI: только при потере ----
                if self.effort != 'fast' and self.roi_detector is not None:
                    for s in (0, 1):
                        if cur[s] is not None:
                            continue
                        tr = tracks[s]
                        center = None
                        if tr.fresh(t_now) and tr.last_wrist is not None:
                            center = tr.predict(t_now)
                        elif pose_wrist[s] is not None:
                            center = pose_wrist[s]

                        if center is None:
                            continue

                        if pose_elbow[s] is not None and pose_wrist[s] is not None:
                            fore_px = np.hypot((pose_elbow[s][0] - pose_wrist[s][0]) * W,
                                               (pose_elbow[s][1] - pose_wrist[s][1]) * H)
                            half = float(np.clip(0.8 * fore_px, 0.12 * max(W, H), 0.35 * max(W, H)))
                        else:
                            half = 0.18 * max(W, H)

                        try:
                            arr, src_code = self._roi_ladder(rgb, center, half, s, aspect, cur[1 - s])
                        except Exception as e:
                            self._err('roi', e, frame_idx, ts_ms)
                            continue

                        if arr is None:
                            continue

                        w = (arr[0, 0], arr[0, 1])
                        in_gate = any(_dist(w, a['pos'], aspect) <= a['gate'] for a in anchors[s])
                        cur[s], cur_src[s] = arr, src_code
                        cur_status[s] = ST_TRACKED if in_gate else ST_UNCERTAIN
                        cur_conf[s] = 0.5 if in_gate else 0.1

                # ---- обновление треков / итоговый статус кадра ----
                for s in (0, 1):
                    tr = tracks[s]
                    if cur[s] is not None:
                        if cur_status[s] == ST_TRACKED:
                            if tr.consecutive_missing > 0 and tr.last_t is not None:
                                cur_status[s] = ST_REACQUIRED
                                tr.reacquisitions += 1
                            tr.update(cur[s], t_now, cur_conf[s])
                            tr.status = cur_status[s]
                        else:
                            if tr.status != ST_UNCERTAIN:
                                tr.uncertain_events += 1
                            tr.status = ST_UNCERTAIN
                            tr.consecutive_missing += 1
                    else:
                        tr.consecutive_missing += 1
                        cur_status[s] = tr.missing_status(t_now)
                        tr.status = cur_status[s]

                    rec[s]['arr'].append(cur[s])
                    rec[s]['src'].append(cur_src[s])
                    rec[s]['status'].append(cur_status[s])
                    rec[s]['conf'].append(cur_conf[s])

                pose_rows.append(pose_row)
                frame_idx += 1

        finally:
            cap.release()
            for d in (hand_det, pose_det):
                if d is not None:
                    try:
                        d.close()
                    except Exception as e:
                        log.warning("Ошибка закрытия детектора: %r", e)

        T = frame_idx
        if T == 0:
            print("  ❌ В видео нет кадров.")
            return pd.DataFrame()

        t, tl = self._build_timeline(pts_ms, T, file_fps, capture_fps, confirmed, dup_frames, header_frames)
        aspect = W / H

        cols = {'frame': np.arange(T), 'timestamp': t}
        side_stats = {}

        for s in (0, 1):
            arr = np.full((T, 21, 3), np.nan)
            for i, a in enumerate(rec[s]['arr']):
                if a is not None:
                    arr[i] = a

            src = np.array(rec[s]['src'], dtype=np.int8)
            status = np.array(rec[s]['status'], dtype=np.int8)
            conf = np.array(rec[s]['conf'], dtype=np.float32)

            present = np.isfinite(arr[:, 0, 0])
            eligible = present & np.isin(status, MEASURABLE_STATUSES)
            reason = self.flag_frames(arr, t, aspect, eligible)
            meas = eligible & (reason == REJ_OK)
            q = self.landmark_quality(arr, t, aspect, capture_fps, present)

            for i in range(21):
                cols[f'x_{i}_{s}'] = arr[:, i, 0]
                cols[f'y_{i}_{s}'] = arr[:, i, 1]
                cols[f'z_{i}_{s}'] = arr[:, i, 2]
                cols[f'q_{i}_{s}'] = q[:, i].astype(np.float32)

            cols[f'hand_src_{s}'] = src
            cols[f'hand_status_{s}'] = status
            cols[f'assoc_conf_{s}'] = conf
            cols[f'reject_{s}'] = reason
            cols[f'meas_{s}'] = meas

            rej = {REJ_NAMES[k]: int(np.sum(reason == k)) for k in (1, 2, 3, 4)}
            side_stats[s] = {
                'detected_frames': int(present.sum()),
                'measured_frames': int(meas.sum()),
                'uncertain_frames': int(np.sum(status == ST_UNCERTAIN)),
                'rejected_frames': int((eligible & ~meas).sum()), 'reject_reasons': rej,
                'missing_frames': int((~present).sum()),
                'roi_frames': int(np.isin(src, ROI_SOURCES).sum()),
                'full_frames': int((src == SRC_FULL).sum()),
                'reverse_frames': 0, 'estimated_frames': 0,
                'reacquisitions': tracks[s].reacquisitions,
                'identity_uncertain_events': tracks[s].uncertain_events,
            }

            nm = 'левая' if s == 0 else 'правая'
            if present.any():
                print(f"  Рука {nm}: обнаружено {present.mean()*100:.0f}% | измерено {meas.mean()*100:.0f}% | "
                      f"неуверенно {np.mean(status == ST_UNCERTAIN)*100:.0f}% | ROI {side_stats[s]['roi_frames']} кадров "
                      f"| отбраковано по геометрии {side_stats[s]['rejected_frames']}")

        la = self.stats['label_agree']
        lt = self.stats['label_total']
        label_agreement = {s: (la[s] / lt[s] if lt[s] >= 20 else None) for s in (0, 1)}

        pose_df = pd.DataFrame(pose_rows)
        df = pd.concat([pd.DataFrame(cols), pose_df.reset_index(drop=True)], axis=1)

        for name in ('wrist_l_x', 'wrist_l_y', 'wrist_r_x', 'wrist_r_y'):
            if name not in df.columns:
                df[name] = np.nan

        df.attrs.update({
            'aspect': float(aspect), 'width': int(W), 'height': int(H),
            'capture_fps': float(capture_fps), 'file_fps': float(file_fps),
            'timeline': tl, 'pipeline_version': PIPELINE_VERSION, 'effort': self.effort,
            'swap_handedness': bool(self.swap_handedness), 'from_cache': False,
            'side_stats': side_stats, 'errors': dict(self.stats['errors']),
            'label_agreement': label_agreement, 'models': self.model_info,
            'units_note': 'x,y — нормированные координаты MediaPipe (НЕ перезаписаны); '
                          'измерения — только кадры meas_{side}=True',
        })

        if self.stats['errors']:
            print(f"  ⚠️  Ошибки MediaPipe: {self.stats['errors']} (подробности в логе)")
        for w in tl['warnings']:
            print(f"  ⚠️  {w}")

        self._save_cache(meta, df)
        return df

    def process_video(self, video_path, real_fps=None, output_csv=None, expected_attempts=None,
                      single_attempt=True, target_hand='auto', manual_segments=None):
        """Совместимая обёртка: извлечение + выбор попыток. Возвращает (df, attempts)."""
        df = self.extract_landmarks(video_path, real_fps=real_fps)
        if df.empty:
            return df, []

        fps = df.attrs['capture_fps']
        attempts = self.select_attempts(df, fps, single_attempt, target_hand)

        # Проставляем attempt_id
        for i, a in enumerate(attempts):
            a.setdefault('attempt_id', i)

        # Если пришла ручная разметка — логируем (использование — на уровне отчётчика/фаз)
        if manual_segments is not None:
            print(f"  📋 Получена ручная разметка фаз ({len(manual_segments) if isinstance(manual_segments, list) else '?'} записей).")

        print(f"  Обнаружено попыток: {len(attempts)}")
        if expected_attempts is not None and len(attempts) != expected_attempts:
            print(f"  ⚠️  ВНИМАНИЕ: ожидалось {expected_attempts} попыток, обнаружено {len(attempts)}.")
            for a in attempts:
                print(f"      hand={a['hand_side']} {a['start_time']:.2f}s -> {a['end_time']:.2f}s "
                      f"(длительность {a['duration']:.2f}s)")

        if output_csv:
            df.to_csv(output_csv, index=False)
            if attempts:
                pd.DataFrame(attempts).to_csv(output_csv.replace('.csv', '_attempts.csv'), index=False)

        return df, attempts

    # ------------------------------------------------------------------
    # ПОПЫТКИ.  start — включительно, end — ИСКЛЮЧИТЕЛЬНО.
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_hand(target_hand):
        if target_hand in (0, 'left', 'l', 'левая'):
            return [0]
        if target_hand in (1, 'right', 'r', 'правая'):
            return [1]
        if target_hand == 'both':
            return [0, 1]
        return None   # auto

    @staticmethod
    def _attempt_dict(df, start, end, side, method, hand_selection):
        t = df['timestamp'].values
        dts = np.diff(t[start:end]) if end - start > 2 else np.array([])
        dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 1.0 / df.attrs.get('capture_fps', 30.0)
        return {
            'start_frame': int(start), 'end_frame': int(end),
            'start_time': float(t[start]), 'end_time': float(t[end - 1] + dt),
            'hand_side': int(side), 'duration': float((end - start) * dt),
            'method': method, 'hand_selection': hand_selection
        }

    def select_attempts(self, df, fps, single_attempt=True, target_hand='auto'):
        sides = self._parse_hand(target_hand)
        if single_attempt:
            return self._whole_video_as_single_attempt(df, fps, sides)
        print("  ⚠️  Режим нескольких попыток — эвристика по вертикальному движению запястья.")
        return self.detect_attempts(df, fps=fps, sides=sides)

    @staticmethod
    def _whole_video_as_single_attempt(df, fps, sides=None):
        aspect = df.attrs.get('aspect', 1.0)
        auto = sides is None
        cand_sides = [0, 1] if auto else sides
        scored = []

        for s in cand_sides:
            mcol = f'meas_{s}'
            if mcol not in df.columns:
                continue
            meas = df[mcol].values.astype(bool)
            if meas.sum() < 10:
                print(f"  ⚠️  Рука {'левая' if s == 0 else 'правая'}: измеренных кадров {int(meas.sum())} (<10) — попытка не создаётся.")
                continue

            x = df[f'x_0_{s}'].values[meas] * aspect
            y = df[f'y_0_{s}'].values[meas]
            amp = float(np.hypot(np.percentile(y, 95) - np.percentile(y, 5), np.percentile(x, 95) - np.percentile(x, 5)))
            scored.append((amp * (0.3 + meas.mean()), s, meas))

        if not scored:
            return []

        if auto:
            scored.sort(key=lambda z: -z[0])
            scored = scored[:1]
            print(f"  ⚠️  Рука выбрана АВТОМАТИЧЕСКИ ({'левая' if scored[0][1] == 0 else 'правая'}) по амплитуде — "
                  f"это может быть не та рука, которой берут кружку. Задай --hand left|right.")

        out = []
        for _, s, meas in scored:
            idx = np.where(meas)[0]
            out.append(MotionEngine._attempt_dict(df, int(idx[0]), int(idx[-1]) + 1, s, 'whole_video',
                                                  'auto' if auto else 'explicit'))
        return out

    def detect_attempts(self, df, fps=60, merge_gap_sec=0.6, min_cycle_duration=0.4, min_amplitude=0.1, sides=None):
        all_attempts = []
        for s in ([0, 1] if sides is None else sides):
            mcol = f'meas_{s}'
            if mcol not in df.columns:
                continue
            y = np.where(df[mcol].values.astype(bool), df[f'y_0_{s}'].values, np.nan)
            all_attempts.extend(self._detect_single_hand_attempts(
                df, s, y, fps=fps, merge_gap_sec=merge_gap_sec,
                min_cycle_duration=min_cycle_duration, min_amplitude=min_amplitude))
        all_attempts.sort(key=lambda x: x['start_frame'])
        return all_attempts

    @staticmethod
    def _merge_presence_segments(present_mask, merge_gap_frames):
        n = len(present_mask)
        raw, start = [], None
        for i in range(n):
            if present_mask[i] and start is None:
                start = i
            elif not present_mask[i] and start is not None:
                raw.append((start, i))
                start = None
        if start is not None:
            raw.append((start, n))
        if not raw:
            return []
        merged = [list(raw[0])]
        for s, e in raw[1:]:
            if s - merged[-1][1] <= merge_gap_frames:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        return [tuple(m) for m in merged]

    def _detect_single_hand_attempts(self, df, hand_side, y_full, fps=60, merge_gap_sec=0.6,
                                     min_cycle_duration=0.4, min_amplitude=0.1):
        from scipy.signal import find_peaks, savgol_filter
        present = np.isfinite(y_full)
        if not present.any():
            return []

        segments = [(s, e) for s, e in self._merge_presence_segments(present, max(int(merge_gap_sec * fps), 1))
                    if e - s > 20]
        attempts = []

        for start, end in segments:
            y_vals = y_full[start:end]
            if np.sum(np.isfinite(y_vals)) < 15:
                continue

            y_i = pd.Series(y_vals).interpolate(limit_direction='both').values
            if len(y_i) > 20:
                w = min(21, (len(y_i) // 2) * 2 + 1)
                y_s = savgol_filter(y_i, w, 3) if w >= 5 else y_i
            else:
                y_s = y_i

            rng = np.nanmax(y_s) - np.nanmin(y_s)
            if rng < 1e-6:
                continue

            raised = 1 - (y_s - np.nanmin(y_s)) / rng
            min_dist = max(int(min_cycle_duration * fps / 2), 5)
            peaks, _ = find_peaks(raised, distance=min_dist, prominence=min_amplitude)

            if len(peaks) == 0:
                continue

            troughs, _ = find_peaks(-raised, distance=min_dist)
            bounds = np.sort(np.concatenate(([0], troughs, [len(raised) - 1])))

            for p in peaks:
                left = int(bounds[bounds <= p][-1]) if np.any(bounds <= p) else 0
                right = int(bounds[bounds >= p][0]) if np.any(bounds >= p) else len(raised) - 1
                a_start = start + left
                a_end = min(start + right + 1, len(df))
                if a_end - a_start < 2:
                    continue

                a = self._attempt_dict(df, a_start, a_end, hand_side, 'heuristic_vertical_wrist', 'explicit')
                if a['duration'] < min_cycle_duration:
                    continue
                attempts.append(a)

        attempts.sort(key=lambda x: x['start_frame'])
        deduped = []
        for a in attempts:
            if deduped and a['start_frame'] < deduped[-1]['end_frame']:
                if a['duration'] > deduped[-1]['duration']:
                    deduped[-1] = a
            else:
                deduped.append(a)
        return deduped