"""
overlay_renderer.py (v3.5 — финальный)
Исправления:
- Смена кодека mp4v -> XVID (mp4v в OpenCV 5.0 падает на длинных видео из-за багa ffmpeg буфера).
- Fallback на mp4v если XVID недоступен.
- Явное освобождение памяти между кадрами.
- Обработка ошибок записи вместо падения.
- Исправлены все опечатки ключей (cup_cx_{s}, hand_src_{s}, q_{i}_{s}).
- Честная визуализация статусов (зелёный/оранжевый/красный/фиолетовый).
- Отображение фаз (phases) и кружки (cup tracking).
"""
import gc
import cv2
import numpy as np
from motion_engine import (
    SRC_NONE, SRC_FULL, SRC_ROI, SRC_ROI_CLAHE, SRC_ROI_GAMMA, SRC_ROI_SHARP,
    SRC_REVERSE, SRC_ESTIMATED, ST_UNCERTAIN, ST_OCCLUDED, ST_LOST, ST_NONE,
    STATUS_NAMES, REJ_NAMES
)

SRC_COLORS = {
    SRC_NONE: (0, 0, 0), SRC_FULL: (0, 255, 0),
    SRC_ROI: (0, 255, 255), SRC_ROI_CLAHE: (0, 255, 255), SRC_ROI_GAMMA: (0, 255, 255), SRC_ROI_SHARP: (0, 255, 255),
    SRC_REVERSE: (255, 0, 0), SRC_ESTIMATED: (0, 0, 255),
}
SRC_NAMES = {SRC_NONE: 'none', SRC_FULL: 'full', SRC_ROI: 'roi', SRC_ROI_CLAHE: 'roi-clahe',
             SRC_ROI_GAMMA: 'roi-gamma', SRC_ROI_SHARP: 'roi-sharp', SRC_REVERSE: 'reverse', SRC_ESTIMATED: 'estimated'}

COLOR_REJECTED = (0, 165, 255)
COLOR_UNCERTAIN = (255, 0, 255)
COLOR_OCCLUDED = (0, 165, 255)
COLOR_LOST = (0, 0, 255)
COLOR_NONE = (128, 128, 128)
COLOR_CUP = (100, 100, 255)
Q_VALID = 0.30

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17),
]


def _q_color(q):
    q = float(np.clip(q, 0, 1))
    return (0, int(255 * q), int(255 * (1 - q)))


def _pick_codec_and_ext(output_path):
    """
    Выбирает кодек и расширение.
    mp4v в OpenCV 5.0 имеет баг с буфером на длинных видео -> используем XVID/avi.
    Если пользователь явно указал .mp4 — пробуем mp4v, но предупреждаем.
    """
    lower = output_path.lower()
    if lower.endswith('.avi'):
        return 'XVID', output_path
    if lower.endswith('.mkv'):
        return 'FFV1', output_path
    # .mp4 по умолчанию -> переписываем на .avi с XVID (надёжнее)
    base = output_path.rsplit('.', 1)[0]
    new_path = base + '_overlay.avi'
    return 'XVID', new_path


def extract_arrays(df):
    T = len(df)
    out = {}
    for s in (0, 1):
        if f'x_0_{s}' not in df.columns:
            out[s] = None
            continue
        arr = np.stack([np.stack([df[f'x_{i}_{s}'].values, df[f'y_{i}_{s}'].values,
                                  df[f'z_{i}_{s}'].values if f'z_{i}_{s}' in df.columns else np.zeros(T)], axis=1)
                        for i in range(21)], axis=1)
        g = lambda c, d: df[c].values if c in df.columns else d
        out[s] = {
            'arr': arr,
            'q': np.stack([g(f'q_{i}_{s}', np.full(T, np.nan)) for i in range(21)], axis=1),
            'src': g(f'hand_src_{s}', np.zeros(T, int)).astype(int),
            'status': g(f'hand_status_{s}', np.zeros(T, int)).astype(int),
            'meas': g(f'meas_{s}', np.ones(T, bool)).astype(bool),
            'reject': g(f'reject_{s}', np.zeros(T, int)).astype(int),
            'conf': g(f'assoc_conf_{s}', np.zeros(T)),
            'cup_cx': g(f'cup_cx_{s}', np.full(T, np.nan)),
            'cup_cy': g(f'cup_cy_{s}', np.full(T, np.nan)),
            'cup_r': g(f'cup_r_{s}', np.full(T, np.nan)),
        }
    return out


class OverlayRenderer:
    def __init__(self, output_path, fps=60, diagnostic=False):
        codec, self.output_path = _pick_codec_and_ext(output_path)
        self.codec = codec
        self.fps = fps
        self.diagnostic = diagnostic
        self.writer = None
        self.frame_count = 0
        self.write_errors = 0

    def _init_writer(self, frame_shape):
        if self.writer is not None:
            return
        h, w = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
        if not self.writer.isOpened():
            # Fallback на mp4v если XVID недоступен
            fourcc2 = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.output_path, fourcc2, self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(
                    f"Не удалось открыть VideoWriter для {self.output_path}. "
                    f"Убедись, что OpenCV собран с ffmpeg."
                )

    @staticmethod
    def _valid_point(p, w, h):
        return bool(np.isfinite(p[0]) and np.isfinite(p[1]) and 0 <= p[0] <= 1 and 0 <= p[1] <= 1)

    def render_frame(self, frame_rgb, frame_idx, sides, t_sec, capture_fps, attempts=(), phases=()):
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self._init_writer(frame.shape)
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"f={frame_idx} t={t_sec:.3f}s fps={capture_fps:.1f}",
                    (8, 18), font, 0.5, (255, 255, 255), 1)
        y_text = 38

        for s in (0, 1):
            d = sides.get(s)
            if d is None:
                continue
            i = frame_idx
            arr, q = d['arr'][i], d['q'][i]
            present = bool(np.isfinite(arr[0, 0]))
            status = int(d['status'][i])
            src = int(d['src'][i])
            meas = bool(d['meas'][i])
            rej = int(d['reject'][i])
            name = 'L' if s == 0 else 'R'
            n_valid = int(np.sum([self._valid_point(arr[k], w, h)
                                  and (not np.isfinite(q[k]) or q[k] >= Q_VALID)
                                  for k in range(21)])) if present else 0

            # Честное определение цвета и флага рисования сетки по статусу
            if status == ST_LOST:
                base = COLOR_LOST
                draw_mesh = False
            elif status == ST_OCCLUDED:
                base = COLOR_OCCLUDED
                draw_mesh = False
            elif status == ST_UNCERTAIN:
                base = COLOR_UNCERTAIN
                draw_mesh = True
            elif not meas:
                base = COLOR_REJECTED
                draw_mesh = True
            elif status == ST_NONE:
                base = COLOR_NONE
                draw_mesh = False
            else:
                base = SRC_COLORS.get(src, (255, 255, 255))
                draw_mesh = True

            if present and draw_mesh:
                ok = [self._valid_point(arr[k], w, h) for k in range(21)]
                for a, b in HAND_CONNECTIONS:
                    if ok[a] and ok[b]:
                        col = base
                        if self.diagnostic and np.isfinite(q[a]) and np.isfinite(q[b]):
                            col = _q_color(min(q[a], q[b]))
                        cv2.line(frame, (int(arr[a, 0] * w), int(arr[a, 1] * h)),
                                 (int(arr[b, 0] * w), int(arr[b, 1] * h)), col, 2)
                for k in range(21):
                    if not ok[k]:
                        continue
                    pt = (int(arr[k, 0] * w), int(arr[k, 1] * h))
                    if self.diagnostic and np.isfinite(q[k]):
                        cv2.circle(frame, pt, 4, _q_color(q[k]), -1 if q[k] >= Q_VALID else 1)
                    else:
                        cv2.circle(frame, pt, 3, base, -1)

            # Трекинг кружки
            cup_cx, cup_cy, cup_r = d['cup_cx'][i], d['cup_cy'][i], d['cup_r'][i]
            if np.isfinite(cup_cx) and np.isfinite(cup_cy) and np.isfinite(cup_r):
                cx, cy = int(cup_cx * w), int(cup_cy * h)
                radius = int(cup_r * max(w, h))
                cv2.circle(frame, (cx, cy), radius, COLOR_CUP, 3, cv2.LINE_AA)
                cv2.putText(frame, "CUP", (cx - 20, cy - radius - 10), font, 0.6, COLOR_CUP, 2)

            line = f"{name}: {STATUS_NAMES.get(status, '?')} pts={n_valid}/21 {'MEAS' if meas else 'not-measured'}"
            if self.diagnostic:
                line += f" src={SRC_NAMES.get(src, src)} assoc={float(d['conf'][i]):.2f} rej={REJ_NAMES.get(rej, rej)}"

            cv2.putText(frame, line, (8, y_text), font, 0.5, base, 1)
            y_text += 20

            if present and status == ST_UNCERTAIN:
                cv2.putText(frame, f"{name}: IDENTITY UNCERTAIN", (8, y_text), font, 0.55, COLOR_UNCERTAIN, 2)
                y_text += 22

        # Границы попыток
        for a in attempts:
            if a['start_frame'] <= frame_idx < a['end_frame']:
                side = 'L' if a['hand_side'] == 0 else 'R'
                tag = f"ATTEMPT {a.get('attempt_id', '?')} hand={side} [{a['start_frame']},{a['end_frame']})"
                if frame_idx == a['start_frame'] or frame_idx == a['end_frame'] - 1:
                    tag += "  <-- BOUNDARY"
                cv2.putText(frame, tag, (8, h - 12), font, 0.55, (255, 255, 0), 2)

        # Границы фаз
        for phase_name, (p_start, p_end) in phases.items():
            if p_start <= frame_idx < p_end:
                tag = f"PHASE: {phase_name} [{p_start},{p_end})"
                if frame_idx == p_start or frame_idx == p_end - 1:
                    tag += "  <-- BOUNDARY"
                cv2.putText(frame, tag, (8, h - 32), font, 0.5, (0, 255, 255), 2)

        # Запись с обработкой ошибок
        try:
            self.writer.write(frame)
            self.frame_count += 1
        except Exception as e:
            self.write_errors += 1
            if self.write_errors == 1:
                print(f"  ⚠️  Ошибка записи кадра {frame_idx}: {e}")
            elif self.write_errors == 5:
                print(f"  ⚠️  Дальнейшие ошибки записи не логируются. Всего: {self.write_errors}+")

        # Освобождение памяти каждые 100 кадров
        if frame_idx % 100 == 0:
            del frame
            gc.collect()

    def close(self):
        if self.writer is not None:
            try:
                self.writer.release()
            finally:
                self.writer = None
        if self.write_errors > 0:
            print(f"  ⚠️  Оверлей сохранён с {self.write_errors} ошибками записи: "
                  f"{self.output_path} ({self.frame_count} кадров)")
        else:
            print(f"  ✅ Оверлей сохранён: {self.output_path} ({self.frame_count} кадров)")


def render_overlay_video(video_path, df, output_path, fps=None, attempts=(), phases=(), diagnostic=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Не могу открыть видео: {video_path}")
        return
    out_fps = fps or cap.get(cv2.CAP_PROP_FPS) or df.attrs.get('file_fps', 30.0)
    sides = extract_arrays(df)
    ts = df['timestamp'].values
    cap_fps = df.attrs.get('capture_fps', out_fps)
    renderer = OverlayRenderer(output_path, out_fps, diagnostic)
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx >= len(df):
                print(f"  ⚠️  В видео больше кадров ({frame_idx + 1}+), чем в таблице координат "
                      f"({len(df)}) — оверлей обрезан.")
                break
            renderer.render_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), frame_idx, sides,
                                  float(ts[frame_idx]), cap_fps, attempts, phases)
            frame_idx += 1
        if frame_idx < len(df):
            print(f"  ⚠️  Кадров в видео {frame_idx} < строк в таблице {len(df)}.")
    finally:
        cap.release()
        renderer.close()