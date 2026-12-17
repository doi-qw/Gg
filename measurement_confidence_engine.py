"""
measurement_confidence_engine.py (v3.3 — Этап 3)

Отвечает на вопрос «этому числу можно верить?» для каждой метрики.
Работает ПОВЕРХ eligibility из BiomechanicsEngine, добавляя требования:
  - к непрерывности непрерывного измеренного участка;
  - к подтверждённости FPS съёмки (для тремора обязательно).

Ключевое исправление v3.3:
  - fps_by_video и fps_confirmed_by_video теперь индексируются по video_idx (int),
    а не по строковому пути. Раньше из-за рассинхрона ключей confidence
    всегда падал в «FPS not confirmed».
  - Все пороги — из config.py, а не хардкод.
  - Причины — упорядоченный список (детерминированный отчёт).
  - Добавлена сессионная сводка: можно ли доверять сессии в целом.
"""
import numpy as np

from config import (
    MIN_MEASURED_FRACTION_KINEMATICS,
    MIN_MEASURED_FRACTION_TREMOR,
    MIN_MEASURED_FRACTION_LEARNING,
    MIN_CONTINUOUS_SEC_KINEMATICS,
    MIN_CONTINUOUS_SEC_TREMOR,
    MIN_CONTINUOUS_SEC_LEARNING,
)


# Правила для каждой метрики. Все пороги — из config.py.
ELIGIBILITY_RULES = {
    'kinematics': {
        'min_measured_fraction': MIN_MEASURED_FRACTION_KINEMATICS,
        'min_continuous_sec':    MIN_CONTINUOUS_SEC_KINEMATICS,
        'require_confirmed_fps': False,
    },
    'tremor': {
        'min_measured_fraction': MIN_MEASURED_FRACTION_TREMOR,
        'min_continuous_sec':    MIN_CONTINUOUS_SEC_TREMOR,
        'require_confirmed_fps': True,   # без подтверждённого FPS тремор НЕ eligible
    },
    'learning': {
        'min_measured_fraction': MIN_MEASURED_FRACTION_LEARNING,
        'min_continuous_sec':    MIN_CONTINUOUS_SEC_LEARNING,
        'require_confirmed_fps': False,
    },
}


class MeasurementConfidenceEngine:

    @staticmethod
    def evaluate_trial(trial, fps, fps_confirmed):
        """
        trial — dict метрик одной попытки из BiomechanicsEngine.extract_metrics.
        fps   — capture_fps этого видео (float).
        fps_confirmed — True, если пользователь задал --fps (шкала времени подтверждена).

        Возвращает {metric_name: {'eligible': bool, 'reason': str, ...}}.
        """
        # Покрытие и длина непрерывного куска — из trial
        measured_fraction = float(trial.get('wrist_measured_coverage') or 0.0)
        longest_sec = float(
            (trial.get('quality') or {}).get('wrist_longest_segment_sec', 0.0)
        )

        out = {}
        for name, rule in ELIGIBILITY_RULES.items():
            reasons = []

            if measured_fraction < rule['min_measured_fraction']:
                reasons.append(
                    f"measured coverage {measured_fraction:.0%} < "
                    f"{rule['min_measured_fraction']:.0%}"
                )

            if longest_sec < rule['min_continuous_sec']:
                reasons.append(
                    f"longest continuous segment {longest_sec:.2f}s < "
                    f"{rule['min_continuous_sec']:.1f}s"
                )

            if rule['require_confirmed_fps'] and not fps_confirmed:
                reasons.append("FPS съёмки не подтверждён (--fps не задан)")

            out[name] = {
                'eligible': len(reasons) == 0,
                'reason': '; '.join(reasons) if reasons else 'ok',
                'measured_fraction': measured_fraction,
                'longest_segment_sec': longest_sec,
                'fps_confirmed': bool(fps_confirmed),
            }
        return out

    @staticmethod
    def evaluate_session(trial_metrics, fps_by_video_idx, fps_confirmed_by_video_idx):
        """
        trial_metrics — список метрик всех попыток.
        fps_by_video_idx — {video_idx (int): fps}.
        fps_confirmed_by_video_idx — {video_idx (int): bool}.

        Возвращает:
            {
              'per_trial':  [...],
              'summary':    {metric_name: {eligible_trials, total, reasons, first_failure}},
              'session':    {kinematics, tremor, learning: True/False — можно ли доверять сессии}
            }
        """
        summary = {
            name: {
                'eligible_trials': 0,
                'total': 0,
                'reasons': [],
                'first_failure': None,
            }
            for name in ELIGIBILITY_RULES
        }
        per_trial = []

        for t in trial_metrics:
            # video_idx — ключ по индексу, а не по пути
            video_idx = t.get('source_video_idx', 0)
            fps = fps_by_video_idx.get(video_idx, 0.0)
            confirmed = fps_confirmed_by_video_idx.get(video_idx, False)

            r = MeasurementConfidenceEngine.evaluate_trial(t, fps, confirmed)
            per_trial.append({
                'attempt_id': t.get('attempt_id'),
                'video_idx': video_idx,
                'video': t.get('source_video'),
                'eligibility': r,
            })

            for name in ELIGIBILITY_RULES:
                summary[name]['total'] += 1
                if r[name]['eligible']:
                    summary[name]['eligible_trials'] += 1
                else:
                    reason = r[name]['reason']
                    if reason not in summary[name]['reasons']:
                        summary[name]['reasons'].append(reason)
                    if summary[name]['first_failure'] is None:
                        summary[name]['first_failure'] = {
                            'attempt_id': t.get('attempt_id'),
                            'reason': reason,
                        }

        # Сессионный вердикт: можно ли доверять сессии по каждой метрике
        session = {}
        for name, rule in ELIGIBILITY_RULES.items():
            s = summary[name]
            # Минимум 1 eligible trial для кинематики/обучения,
            # минимум 1 eligible trial И подтверждённый FPS для тремора
            if name == 'tremor':
                session[name] = (s['eligible_trials'] >= 1 and
                                 any(fps_confirmed_by_video_idx.values()))
            else:
                session[name] = s['eligible_trials'] >= 1

        return {
            'per_trial': per_trial,
            'summary': summary,
            'session': session,
        }