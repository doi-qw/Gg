"""
data_quality_engine.py — отчёт о качестве ДАННЫХ (не о моторике).
Отвечает на вопрос «можно ли вообще доверять числам», а не «какие числа».
Не оценивает пока: освещённость, смаз, неподвижность камеры, видимость кружки (см. аудит 17.1) —
для этого нужны изображения/детектор кружки; здесь только то, что следует из извлечённых координат.
"""
import numpy as np

SIDE_NAMES = {0: 'left', 1: 'right'}


def build_video_quality(df, attempts, trials):
    """df — результат MotionEngine.extract_landmarks; trials — метрики попыток ЭТОГО видео."""
    a = df.attrs
    tl = a.get('timeline', {})
    q = {
        'video': {
            'file_fps': tl.get('file_fps'),
            'capture_fps': tl.get('capture_fps'),
            'effective_fps': tl.get('effective_fps'),
            'fps_confirmed': tl.get('confirmed'),
            'frame_count': tl.get('frames_read'),
            'frame_count_header': tl.get('frames_header'),
            'duration_sec': tl.get('duration_sec'),
            'timeline_source': tl.get('source'),
            'vfr': tl.get('vfr'),
            'duplicate_frames': tl.get('duplicate_frames'),
            'gap_frames': tl.get('gap_frames'),
            'warnings': list(tl.get('warnings', [])),
            'from_cache': a.get('from_cache'),
            'pipeline_version': a.get('pipeline_version'),
            'resolution': [a.get('width'), a.get('height')],
        },
        'hands': {SIDE_NAMES[s]: a.get('side_stats', {}).get(s) for s in (0, 1)},
        'handedness_label_agreement': {SIDE_NAMES[s]: v for s, v in (a.get('label_agreement') or {}).items()},
        'mediapipe_errors': a.get('errors', {}),
    }
    ok_trials = [t for t in trials if not t.get('insufficient_hand_data')]
    qs = [t.get('quality', {}) for t in trials]
    q['biomechanics'] = {
        'rejected_frames_frame_level': int(sum(x.get('frame_level_rejected', 0) for x in qs)),
        'rejected_landmarks_bone': int(sum(x.get('bone_rejected_points', 0) for x in qs)),
        'rejected_landmarks_out_of_bounds': int(sum(x.get('out_of_bounds_points', 0) for x in qs)),
        'hampel_rejected': int(sum(x.get('hampel_rejected', 0) for x in qs)),
        'jumps_rejected': int(sum(x.get('jumps_rejected', 0) for x in qs)),
        'nan_in_derivatives': int(sum(x.get('nan_in_derivatives', 0) for x in qs)),
        'valid_continuous_segments_wrist': int(sum(x.get('wrist_valid_segments', 0) for x in qs)),
        'longest_valid_segment_sec_wrist': max([x.get('wrist_longest_segment_sec', 0.0) for x in qs] or [0.0]),
    }
    elig = [t.get('eligibility', {}) for t in trials]
    kin = [e.get('kinematics', False) for e in elig]
    trm = [e.get('tremor', False) for e in elig]
    lrn = [e.get('learning', False) for e in elig]
    reasons = sorted({r for e in elig for r in e.get('reasons', [])})
    if not ok_trials or not any(kin):
        status = 'INSUFFICIENT'
    elif (not tl.get('confirmed')) or tl.get('vfr') or tl.get('warnings') or not all(kin) or not any(trm):
        status = 'LIMITED'
    else:
        status = 'OK'
    q['analysis'] = {
        'kinematics_eligible_trials': int(sum(kin)),
        'tremor_eligible_trials': int(sum(trm)),
        'learning_eligible_trials': int(sum(lrn)),
        'n_trials': len(trials),
        'reasons': reasons,
        'overall_quality_status': status,
        'not_assessed': ['illumination', 'motion_blur', 'camera_stability', 'cup_visibility', 'finger_occlusion_by_cup'],
    }
    return q


def _f(v, fmt='{:.2f}'):
    return 'n/a' if v is None else (fmt.format(v) if isinstance(v, (int, float, np.floating)) else str(v))


def format_quality_report(name, q):
    v, b, an = q['video'], q['biomechanics'], q['analysis']
    L = [f"  DATA QUALITY REPORT — {name}",
         f"    Video FPS (file): {_f(v['file_fps'])}   Capture FPS: {_f(v['capture_fps'])}  "
         f"({'подтверждён' if v['fps_confirmed'] else 'НЕ подтверждён'})   Effective: {_f(v['effective_fps'])}",
         f"    Frames: {v['frame_count']} (заголовок {v['frame_count_header']})   Duration: {_f(v['duration_sec'])} s    "
         f"timeline: {v['timeline_source']}   дубли кадров: {v['duplicate_frames']}   from_cache: {v['from_cache']}"]
    for side, st in q['hands'].items():
        if not st:
            continue
        L += [f"    {side.capitalize()} hand:",
              f"      detected frames: {st['detected_frames']}   measured frames: {st['measured_frames']}    "
              f"uncertain: {st['uncertain_frames']}   missing: {st['missing_frames']}",
              f"      ROI frames: {st['roi_frames']}   reverse: {st['reverse_frames']}   estimated: {st['estimated_frames']}    "
              f"геом. отбраковано: {st['rejected_frames']} {st['reject_reasons']}",
              f"      reacquisitions: {st['reacquisitions']}   identity-uncertain events: {st['identity_uncertain_events']}"]
    agree = q.get('handedness_label_agreement') or {}
    if any(x is not None for x in agree.values()):
        L.append("      handedness label vs pose side agreement:  " +
                 ",  ".join(f"{k}={_f(x, '{:.0%}')}" for k, x in agree.items()) +
                 "  (≈0% -> конвенция left/right перевёрнута: смени --no-swap-handedness; ≈100% -> верна)")
    L += ["    Biomechanics:",
          f"      rejected frames: {b['rejected_frames_frame_level']}   rejected landmarks (bone/oob):  "
          f"{b['rejected_landmarks_bone']}/{b['rejected_landmarks_out_of_bounds']}   hampel: {b['hampel_rejected']}    "
          f"jumps: {b['jumps_rejected']}   NaN в производных: {b['nan_in_derivatives']}",
          f"      valid continuous segments (wrist): {b['valid_continuous_segments_wrist']}    "
          f"longest: {_f(b['longest_valid_segment_sec_wrist'])} s",
          "    Analysis:",
          f"      kinematics eligible: {an['kinematics_eligible_trials']}/{an['n_trials']}    "
          f"tremor eligible: {an['tremor_eligible_trials']}/{an['n_trials']}    "
          f"learning eligible: {an['learning_eligible_trials']}/{an['n_trials']}",
          f"      overall quality status: {an['overall_quality_status']}"]
    for r in an['reasons']:
        L.append(f"        - {r}")
    for w in v['warnings']:
        L.append(f"        ! {w}")
    if q['mediapipe_errors']:
        L.append(f"    MediaPipe errors: {q['mediapipe_errors']}")
    return "\n".join(L)