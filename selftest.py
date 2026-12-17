"""
selftest.py — проверки на СИНТЕТИЧЕСКИХ данных (без моделей MediaPipe и без сети).
Запуск: python selftest.py
v4.0: удалены заглушки TremorEngine/LearningEngine. Импортируются реальные модули.
Добавлен сквозной тест на >= 4 попытках одной руки с проверкой K и learning_rate.
"""
import os
import sys
import tempfile
import shutil
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Реальные импорты (без заглушек)
import motion_engine as me
from motion_engine import MotionEngine, HandTrack
from biomechanics_engine import BiomechanicsEngine as BE
from tremor_engine import TremorEngine
from learning_engine import LearningEngine
from config import MIN_TREMOR_SEC, MIN_TREMOR_SEGMENT_SEC, TREMOR_HP_HZ

PASS, FAIL = [], []

def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name} {info}")

# ======================================================================
print("\n1. Hampel: выбросы удаляются, колебания 3-12 Гц сохраняются")
for fs in (240, 120, 60, 30):
    t = np.arange(0, 3, 1 / fs)
    rng = np.random.default_rng(0)
    for f0 in (3, 5, 8, 12):
        if f0 >= fs / 2.5:
            continue
        A = 0.002
        x = 0.5 + A * np.sin(2 * np.pi * f0 * t) + rng.normal(0, 2e-4, len(t))
        y = 0.5 + A * np.cos(2 * np.pi * f0 * t) + rng.normal(0, 2e-4, len(t))
        bad = BE.hampel_mask(x, y)
        check(f"fs={fs} f={f0}Гц: ложных отбраковок <=2%", bad.mean() <= 0.02,
              f"({bad.mean()*100:.1f}%)")
    x = 0.5 + 0.001 * np.sin(2 * np.pi * 5 * t)
    y = x.copy()
    spikes = [40, 90, 150] if len(t) > 160 else [20, 40]
    for k in spikes:
        x[k] += 0.3
    bad = BE.hampel_mask(x, y)
    check(f"fs={fs}: одиночные скачки найдены", all(bad[k] for k in spikes))

# ======================================================================
print("\n2. Биомеханика: координаты для тремора, длительность по t")

def synth_df(T=1200, fps=240.0, aspect=16 / 9, gap=(300, 330), tremor_hz=6.0, side=1):
    t = np.arange(T) / fps
    wx = 0.5 + 0.05 * np.sin(2 * np.pi * 0.4 * t) + 0.0015 * np.sin(2 * np.pi * tremor_hz * t)
    wy = 0.5 + 0.03 * np.cos(2 * np.pi * 0.3 * t) + 0.0015 * np.cos(2 * np.pi * tremor_hz * t)
    tmpl = np.array([[0, 0], [-.03, -.03], [-.05, -.06], [-.07, -.08], [-.09, -.10],
                     [-.02, -.09], [-.02, -.13], [-.02, -.16], [-.02, -.19],
                     [0, -.10], [0, -.14], [0, -.18], [0, -.21],
                     [.02, -.09], [.02, -.13], [.02, -.16], [.02, -.19],
                     [.04, -.08], [.04, -.11], [.04, -.13], [.04, -.15]])
    cols = {'frame': np.arange(T), 'timestamp': t}
    for s in (0, 1):
        for i in range(21):
            px = wx + tmpl[i, 0] / aspect
            py = wy + tmpl[i, 1]
            if s == side and gap:
                px = px.copy()
                py = py.copy()
                px[gap[0]:gap[1]] = np.nan
                py[gap[0]:gap[1]] = np.nan
            if s != side:
                px = np.full(T, np.nan)
                py = np.full(T, np.nan)
            cols[f'x_{i}_{s}'] = px
            cols[f'y_{i}_{s}'] = py
            cols[f'z_{i}_{s}'] = np.full(T, 0.01 * i) if s == side else np.full(T, np.nan)
        m = np.isfinite(cols[f'x_0_{s}'])
        cols[f'meas_{s}'] = m
    df = pd.DataFrame(cols)
    df.attrs['aspect'] = aspect
    return df

df = synth_df()
att = [{'attempt_id': 7, 'start_frame': 0, 'end_frame': len(df),
        'hand_side': 1, 'duration': len(df) / 240}]
M = BE().extract_metrics(df, att, fps=240)[0]

check("attempt_id сохранён", M['attempt_id'] == 7)
check("покрытие запястья ≈ 1 - gap",
      abs(M['wrist_coverage'] - (1 - 30 / 1200)) < 0.03, f"({M['wrist_coverage']:.3f})")
check("в дыре НЕТ измеренных кадров — два участка",
      M['quality']['wrist_valid_segments'] == 2,
      f"({M['quality']['wrist_valid_segments']})")
fin = all(np.isfinite(v) for k, v in M.items()
          if k in ('mean_velocity_all_landmarks', 'mean_jerk_all_landmarks'))
check("метрики конечны", fin)
check("группы пальцев посчитаны раздельно",
      all(M['group_metrics'][g] is not None
          for g in ('wrist', 'palm', 'thumb', 'index', 'other_fingers')))

# Тремор: координаты, не скорость
check("wrist_tremor_segments — список кортежей (x, y)",
      isinstance(M.get('wrist_tremor_segments'), list) and len(M['wrist_tremor_segments']) >= 1)
check("wrist_tremor_total_sec >= 2.0 с",
      M.get('wrist_tremor_total_sec', 0) >= 2.0 - 1e-9,
      f"({M.get('wrist_tremor_total_sec'):.2f} с)")
check("eligibility.tremor=True", M['eligibility']['tremor'])

# Длительность по реальным меткам
check("wrist_longest_segment_sec считается по t, не len/fps",
      M['quality']['wrist_longest_segment_sec'] > 0,
      f"({M['quality']['wrist_longest_segment_sec']:.3f} с)")

# Короткий участок -> тремор недопустим
df2 = synth_df(T=300, gap=None)
M2 = BE().extract_metrics(df2, [dict(att[0], end_frame=300, duration=1.25)], fps=240)[0]
check("короткий участок (1.25 с) -> tremor НЕ eligible", not M2['eligibility']['tremor'])

# Скорость масштабируется с реальным временем
dfa = synth_df(T=480, gap=None)
Ma = BE().extract_metrics(dfa, [dict(att[0], end_frame=480, duration=2.0)], fps=240)[0]
dfb = dfa.copy()
dfb['timestamp'] = np.arange(480) / 30.0
Mb = BE().extract_metrics(dfb, [dict(att[0], end_frame=480, duration=16.0)], fps=30)[0]
ratio = Ma['mean_velocity_all_landmarks'] / Mb['mean_velocity_all_landmarks']
check("скорость масштабируется с реальным временем (240/30=8)",
      abs(ratio - 8) < 0.5, f"(ratio={ratio:.2f})")

# Кость: один кончик улетел -> бракуется ТОЧКА
dfd = synth_df(T=480, gap=None)
dfd.loc[100:110, 'x_8_1'] += 0.05
dfd.loc[100:110, 'y_8_1'] -= 0.12
arr_iso = np.stack([np.stack([dfd[f'x_{i}_1'].values * dfd.attrs['aspect'],
                              dfd[f'y_{i}_1'].values], 1) for i in range(21)], 1)
okm = BE.landmark_bone_validity(arr_iso, 240)
check("кончик с ошибкой отбракован", (~okm[100:111, 8]).all())
check("остальные точки и кадр не выбрасываются", okm[100:111, [0, 4, 12, 20]].all())

# ======================================================================
print("\n3. TremorEngine: 2D PSD, координаты, multi-segment")
fs = 240
t = np.arange(0, 5, 1 / fs)
rng = np.random.default_rng(42)

# Сигнал с тремором 6 Гц
x = 0.5 + 0.002 * np.sin(2 * np.pi * 6 * t) + rng.normal(0, 1e-4, len(t))
y = 0.5 + 0.002 * np.cos(2 * np.pi * 6 * t) + rng.normal(0, 1e-4, len(t))

eng = TremorEngine(fs=fs)
feats = eng.extract_tremor_features([(x, y)])
check("TremorEngine: статус ok", feats.get('status') == 'ok')
check("dominant_frequency ≈ 6 Гц",
      feats.get('dominant_frequency') is not None and
      abs(feats['dominant_frequency'] - 6) < 0.7,
      f"({feats.get('dominant_frequency')})")
check("мощность 3-7 Гц >> 8-12 Гц",
      feats['power_band_3_7'] > 5 * feats['power_band_8_12'])

# Multi-segment: два куска с разрывом
x1, y1 = x[:500], y[:500]
x2, y2 = x[700:1200], y[700:1200]
feats2 = eng.extract_tremor_features([(x1, y1), (x2, y2)])
check("multi-segment: тремор считается по сумме",
      feats2.get('status') == 'ok' and feats2.get('n_segments') == 2)

# Недостаточно данных
feats3 = eng.extract_tremor_features([(x[:50], y[:50])])
check("короткий сегмент -> insufficient_length",
      feats3.get('status') == 'insufficient_length')

# ======================================================================
print("\n4. Сопоставление рук (венгерский алгоритм)")
ASP = 16 / 9

def cand(x, y, label):
    a = np.zeros((21, 3))
    a[0, :2] = (x, y)
    return {'arr': a, 'wrist': (x, y), 'label_side': label}

def anc(pos, kind='pose', gate=0.2):
    return {'pos': pos, 'gate': gate, 'kind': kind}

c = [cand(0.30, 0.50, 0), cand(0.40, 0.50, 1)]
a = {0: [anc((0.33, 0.50))], 1: [anc((0.37, 0.50))]}
r = MotionEngine._assign_hands(c, a, ASP)
check("глобальное оптимальное назначение",
      r[0]['ci'] == 0 and r[1]['ci'] == 1 and r[0]['status'] == me.ST_TRACKED)

c = [cand(0.30, 0.50, 1), cand(0.70, 0.50, 0)]
a = {0: [anc((0.30, 0.50))], 1: [anc((0.70, 0.50))]}
r = MotionEngine._assign_hands(c, a, ASP)
check("неверная метка handedness не ломает привязку по Pose",
      r[0]['ci'] == 0 and r[1]['ci'] == 1)

c = [cand(0.80, 0.50, 1)]
r = MotionEngine._assign_hands(c, {0: [anc((0.2, 0.5))], 1: [anc((0.40, 0.50))]}, ASP)
check("вне ворот + совпавшая метка -> UNCERTAIN",
      1 in r and r[1]['status'] == me.ST_UNCERTAIN)

r = MotionEngine._assign_hands([cand(0.80, 0.50, 0)],
                               {0: [anc((0.2, 0.5))], 1: [anc((0.40, 0.50))]}, ASP)
check("вне ворот обеих сторон и метка не совпала -> не заполняем зря", 1 not in r)

r = MotionEngine._assign_hands([cand(0.5, 0.5, 1)], {0: [], 1: []}, ASP, pose_available=True)
check("нет якорей -> UNCERTAIN", r[1]['status'] == me.ST_UNCERTAIN)

r = MotionEngine._assign_hands([cand(0.5, 0.5, 1)], {0: [], 1: []}, ASP, pose_available=False)
check("без Pose-модели handedness-only допускается",
      r[1]['status'] == me.ST_TRACKED and r[1]['conf'] <= 0.5)

r = MotionEngine._assign_hands([cand(0.5, 0.5, 0), cand(0.505, 0.5, 1)],
                               {0: [anc((0.5, 0.5))], 1: [anc((0.5, 0.5))]}, ASP)
check("одна физическая рука не занимает обе стороны", len(r) == 1)

d = me._dist((0.5, 0.5), (0.6, 0.5), ASP)
check("расстояния изотропные (x*aspect)", abs(d - 0.1 * ASP) < 1e-9)

tr = HandTrack(1)
tr.update(np.array([[0.5, 0.5, 0]] * 21), 0.0, 1.0)
tr.update(np.array([[0.52, 0.5, 0]] * 21), 0.1, 1.0)
p = tr.predict(0.2)
check("HandTrack прогнозирует по скорости", p[0] > 0.52)

# ======================================================================
print("\n5. LearningEngine: K и learning_rate по >= 4 попыткам")

# Синтез 5 попыток одной руки с уменьшающейся вариабельностью
trials = []
rng = np.random.default_rng(99)
for i in range(5):
    # Вариабельность уменьшается: sigma = 0.1, 0.08, 0.06, 0.05, 0.04
    sigma = 0.1 - i * 0.015
    mean_vel = 0.5 + i * 0.05  # скорость растёт (обучение)
    trials.append({
        'hand_side': 1,
        'mean_velocity_all_landmarks': mean_vel + rng.normal(0, sigma * 0.1),
        'std_velocity_all_landmarks': sigma,
        'eligibility': {'learning': True},
    })

le = LearningEngine()
res = le.analyze_session(trials, fps=240)
check("LearningEngine: результат не None при 5 попытках", res is not None)
if res:
    check("K > 0 (вариабельность уменьшается)",
          res.get('adaptation_coefficient_K') is not None and
          res['adaptation_coefficient_K'] > 0,
          f"(K={res.get('adaptation_coefficient_K')})")
    check("learning_rate > 0 (скорость растёт)",
          res.get('learning_rate') is not None and
          res['learning_rate'] > 0,
          f"(LR={res.get('learning_rate')})")

# Менее 2 попыток -> None
res2 = le.analyze_session([trials[0]], fps=240)
check("1 попытка -> None", res2 is None)

# ======================================================================
print("\n6. Сквозной прогон: синтетическое видео + фейковые детекторы")
tmp = tempfile.mkdtemp()
os.chdir(tmp)

import cv2
FPS_CAP, T, Wd, Hd = 240.0, 1200, 160, 90
vp = os.path.join(tmp, 'syn.mp4')
vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (Wd, Hd))
rng = np.random.default_rng(3)
for k in range(T):
    vw.write(rng.integers(0, 255, (Hd, Wd, 3), dtype=np.uint8))
vw.release()

TM = np.array([[0, 0], [-.03, -.03], [-.05, -.06], [-.07, -.08], [-.09, -.10],
               [-.02, -.09], [-.02, -.13], [-.02, -.16], [-.02, -.19],
               [0, -.10], [0, -.14], [0, -.18], [0, -.21],
               [.02, -.09], [.02, -.13], [.02, -.16], [.02, -.19],
               [.04, -.08], [.04, -.11], [.04, -.13], [.04, -.15]])

def hand_pos(side, tsec):
    if side == 1:
        return (0.3 + 0.05 * np.sin(2 * np.pi * 0.4 * tsec) +
                0.0015 * np.sin(2 * np.pi * 6 * tsec),
                0.6 + 0.03 * np.cos(2 * np.pi * 0.3 * tsec) +
                0.0015 * np.cos(2 * np.pi * 6 * tsec))
    return 0.7, 0.6

def lm_list(side, tsec, teleport=False, small=False):
    x, y = hand_pos(side, tsec)
    if teleport:
        x += 0.3
    if small:
        x += 0.05
    pts = [NS(x=x + TM[i, 0] / (Wd / Hd), y=y + TM[i, 1], z=0.0) for i in range(21)]
    return pts

class FakeHand:
    def detect_for_video(self, img, ts_ms):
        k = int(round(ts_ms / 1000 * FPS_CAP))
        tsec = ts_ms / 1000
        hl, hd = [], []
        if not (300 <= k < 330):
            lab = 'Right' if 440 <= k < 445 else 'Left'
            hl.append(lm_list(1, tsec, teleport=(k == 600), small=(k == 700)))
            hd.append([NS(category_name=lab, score=0.9)])
        hl.append(lm_list(0, tsec))
        hd.append([NS(category_name='Right', score=0.9)])
        return NS(hand_landmarks=hl, handedness=hd)
    def close(self):
        pass

class FakePose:
    def detect_for_video(self, img, ts_ms):
        tsec = ts_ms / 1000
        lms = [NS(x=0.5, y=0.5, z=0, visibility=0.9) for _ in range(33)]
        lms[15] = NS(x=hand_pos(0, tsec)[0], y=hand_pos(0, tsec)[1], z=0, visibility=0.9)
        lms[16] = NS(x=hand_pos(1, tsec)[0], y=hand_pos(1, tsec)[1], z=0, visibility=0.9)
        return NS(pose_landmarks=[lms])
    def close(self):
        pass

def make_engine(effort='fast', use_cache=False, swap=True):
    e = object.__new__(MotionEngine)
    e.effort, e.swap_handedness, e.use_cache, e.roi_detector, e.stats = (
        effort, swap, use_cache, None, {})
    e.pose_model_path, e.hand_model_path = None, 'x'
    e.model_info = {'hand_model': 'fake', 'pose_model': 'fake', 'mediapipe': 'fake'}
    e._last_step = {0: 'base', 1: 'base'}
    e._make_video_detectors = lambda: (FakeHand(), FakePose())
    return e

me.CACHE_DIR = me.Path(tmp) / '.cache'
eng = make_engine()
df, atts = eng.process_video(vp, real_fps=FPS_CAP, single_attempt=True, target_hand='right')

check("df не пустой, T кадров", len(df) == T, f"({len(df)})")
check("capture_fps=240, file_fps=30 различаются",
      df.attrs['capture_fps'] == 240 and abs(df.attrs['file_fps'] - 30) < 1e-6)
check("timestamp = idx/240", abs(df['timestamp'].iloc[-1] - (T - 1) / 240) < 1e-6)
check("handedness swap: правая рука (side=1) найдена",
      df['hand_status_1'].isin([me.ST_TRACKED, me.ST_REACQUIRED]).mean() > 0.9)
check("пропуск 300-329: нет координат",
      df.loc[300:329, 'x_0_1'].isna().all())
check("пропуск помечен OCCLUDED",
      (df.loc[300:329, 'hand_status_1'] == me.ST_OCCLUDED).all())
check("после пропуска REACQUIRED",
      df.loc[330, 'hand_status_1'] == me.ST_REACQUIRED)

# Репортер
import diagnostic_reporter as dr
dr.MotionEngine = lambda **kw: make_engine(kw.get('effort', 'fast'),
                                           kw.get('use_cache', False),
                                           kw.get('swap_handedness', True))
rep = dr.DiagnosticReporter().generate_report(
    [vp], 'TEST', real_fps=FPS_CAP, effort='fast', target_hand='right',
    use_cache=False, out_dir=os.path.join(tmp, 'res'))
tr = rep['tremor']
check("тремор посчитан, статус ok", tr['status'] == 'ok', f"({tr.get('reason')})")
check("доминирующая частота ≈ 6 Гц",
      tr['status'] == 'ok' and tr.get('dominant_frequency') is not None and
      abs(tr['dominant_frequency'] - 6) < 0.7,
      f"({tr.get('dominant_frequency')})")
check("мощность в 3-7 Гц >> 8-12 Гц",
      tr['status'] == 'ok' and tr['power_band_3_7'] > 5 * tr['power_band_8_12'])
check("нейтральные названия полос",
      'power_band_3_7' in tr and 'power_parkinsonian' not in tr)
check("learning: нет данных -> None, а не 0",
      rep['learning']['adaptation_coefficient_K'] is None)
check("source_video присвоен по attempt_id",
      all(a.get('source_video') == vp for a in rep['attempts']))

# Без подтверждённого FPS тремор не считается
rep2 = dr.DiagnosticReporter().generate_report(
    [vp], 'T2', real_fps=None, effort='fast', target_hand='right', use_cache=False)
check("FPS не подтверждён -> тремор n/a",
      rep2['tremor']['status'] == 'insufficient_data')

shutil.rmtree(tmp, ignore_errors=True)

print(f"\nИТОГО: {len(PASS)} OK, {len(FAIL)} FAIL")
if FAIL:
    print("FAIL:", *FAIL, sep="\n  - ")
    sys.exit(1)
sys.exit(0)