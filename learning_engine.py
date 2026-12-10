"""
learning_engine.py (v4.2 — Этап 3)

Принципы:
1. NaN в mean_velocity/std_velocity НЕ ломает расчёт — такие попытки
   фильтруются ДО агрегации.
2. Деление на 0 защищено через np.isclose(v1, 0), а не v1 == 0.
3. Если в попытках есть cup_condition/cup_id — адаптация считается
   ОТДЕЛЬНО для каждого условия, а не смешивается. Это критично
   для протоколов с разными кружками (обычная/скользкая/тяжёлая).
4. Добавлены stability_index, within_trial_variability,
   between_trial_variability — их запрашивает DiagnosticReporter.
5. Расчёт по группам точек (wrist / pinch) — отдельно, на основе
   group_metrics из BiomechanicsEngine.
6. Все пороги — из config.py (LEARNING_LANDMARK_GROUPS).
"""
import numpy as np
from config import LEARNING_LANDMARK_GROUPS


class LearningEngine:
    MIN_TRIALS_FOR_ADAPTATION = 4

    # ------------------------------------------------------------------
    @staticmethod
    def _safe_ratio(numerator, denominator):
        """(numerator / denominator) * 100 с защитой от NaN/0/inf."""
        if numerator is None or denominator is None:
            return None
        if not (np.isfinite(numerator) and np.isfinite(denominator)):
            return None
        if np.isclose(denominator, 0.0, atol=1e-9):
            return None
        return float(((numerator - denominator) / numerator) * 100.0)

    @staticmethod
    def compute_adaptation_coefficient(var_first, var_second):
        """K = ((var_first - var_second) / var_first) * 100.
        K > 0 — вариабельность уменьшается (адаптация)."""
        return LearningEngine._safe_ratio(var_first, var_second)

    @staticmethod
    def compute_learning_rate(mean_first, mean_second):
        """LR = ((mean_second - mean_first) / mean_first) * 100.
        LR > 0 — скорость растёт (обучение)."""
        if mean_first is None or mean_second is None:
            return None
        if not (np.isfinite(mean_first) and np.isfinite(mean_second)):
            return None
        if np.isclose(mean_first, 0.0, atol=1e-9):
            return None
        return float(((mean_second - mean_first) / mean_first) * 100.0)

    # ------------------------------------------------------------------
    @staticmethod
    def _filter_finite(values):
        """Отбрасывает NaN/inf из списка float."""
        return [float(v) for v in values if np.isfinite(v)]

    @staticmethod
    def _group_trials_by_condition(trials):
        """
        Группирует попытки по cup_condition (или cup_id).
        Если ни у одной попытки нет условия — все попадают в одну группу '__default__'.
        Возвращает dict {condition: [trials]}.
        """
        groups = {}
        for t in trials:
            cond = (t.get('trial_meta', {}).get('cup_condition')
                    or t.get('cup_condition')
                    or t.get('trial_meta', {}).get('cup_id')
                    or t.get('cup_id')
                    or '__default__')
            groups.setdefault(cond, []).append(t)
        return groups

    # ------------------------------------------------------------------
    def _compute_for_hand(self, trials):
        """
        Расчёт адаптации для одной руки по списку попыток.
        Возвращает dict с K, LR, stability_index и т.д., либо None.
        """
        if len(trials) < 2:
            return None

        # ---- Базовые метрики по всей попытке ----
        means_raw = [float(t.get('mean_velocity_all_landmarks', np.nan)) for t in trials]
        sigmas_raw = [float(t.get('std_velocity_all_landmarks', np.nan)) for t in trials]
        means = self._filter_finite(means_raw)
        sigmas = self._filter_finite(sigmas_raw)

        # Для K/LR нужно минимум 2 валидных значения; для разделения на половины — минимум 4
        if len(means) < 2 or len(sigmas) < 2:
            return None

        # ---- Вариативность внутри попыток и между попытками ----
        within_trial_var = float(np.mean(sigmas)) if sigmas else None
        between_trial_var = float(np.std(means)) if len(means) >= 2 else None

        # ---- K и LR по halves ----
        K, LR = None, None
        if len(means) >= self.MIN_TRIALS_FOR_ADAPTATION and len(sigmas) >= self.MIN_TRIALS_FOR_ADAPTATION:
            # Берём только валидные индексы (где оба means и sigmas конечны)
            valid_idx = [i for i, (m, s) in enumerate(zip(means_raw, sigmas_raw))
                         if np.isfinite(m) and np.isfinite(s)]
            if len(valid_idx) >= self.MIN_TRIALS_FOR_ADAPTATION:
                half = len(valid_idx) // 2
                first_idx = valid_idx[:half]
                second_idx = valid_idx[half:]
                var_first = float(np.std([sigmas_raw[i] for i in first_idx]))
                var_second = float(np.std([sigmas_raw[i] for i in second_idx]))
                mean_first = float(np.mean([means_raw[i] for i in first_idx]))
                mean_second = float(np.mean([means_raw[i] for i in second_idx]))
                K = self.compute_adaptation_coefficient(var_first, var_second)
                LR = self.compute_learning_rate(mean_first, mean_second)

        # ---- Stability index: 1 - CV (коэффициент вариации) ----
        # Чем стабильнее, тем ближе к 1. Отрицательный — очень нестабильно.
        stability_index = None
        if between_trial_var is not None and len(means) >= 2:
            m_abs = float(np.mean(np.abs(means)))
            if m_abs > 1e-9:
                cv = between_trial_var / m_abs
                stability_index = float(max(0.0, 1.0 - cv))

        # ---- Расчёт по фазам (если есть) ----
        phase_results = {}
        if 'phase_metrics' in trials[0]:
            for phase_name in trials[0]['phase_metrics'].keys():
                p_means = [
                    float(t['phase_metrics'][phase_name]['mean_vel'])
                    for t in trials
                    if phase_name in (t.get('phase_metrics') or {})
                    and np.isfinite(t['phase_metrics'][phase_name]['mean_vel'])
                ]
                if len(p_means) < 2:
                    continue
                half = len(p_means) // 2
                p_var_first = float(np.std(p_means[:half]))
                p_var_second = float(np.std(p_means[half:]))
                p_mean_first = float(np.mean(p_means[:half]))
                p_mean_second = float(np.mean(p_means[half:]))
                phase_results[phase_name] = {
                    'K': self.compute_adaptation_coefficient(p_var_first, p_var_second),
                    'LR': self.compute_learning_rate(p_mean_first, p_mean_second),
                    'n_trials': len(p_means),
                }

        # ---- Расчёт по группам точек (wrist / pinch) ----
        group_results = {}
        for group_name, indices in LEARNING_LANDMARK_GROUPS.items():
            g_means = []
            for t in trials:
                gm = t.get('group_metrics') or {}
                g = gm.get(group_name)
                if g is None or not np.isfinite(g.get('mean_vel', np.nan)):
                    continue
                g_means.append(float(g['mean_vel']))
            if len(g_means) < 2:
                continue
            half = len(g_means) // 2
            group_results[group_name] = {
                'mean_first_half': float(np.mean(g_means[:half])),
                'mean_second_half': float(np.mean(g_means[half:])),
                'LR': self.compute_learning_rate(
                    float(np.mean(g_means[:half])),
                    float(np.mean(g_means[half:])),
                ),
                'n_trials': len(g_means),
            }

        return {
            'adaptation_coefficient_K': K,
            'learning_rate': LR,
            'stability_index': stability_index,
            'within_trial_variability': within_trial_var,
            'between_trial_variability': between_trial_var,
            'num_trials_used': len(trials),
            'num_valid_trials': len(means),
            'phase_results': phase_results,
            'group_results': group_results,
        }

    # ------------------------------------------------------------------
    def analyze_session(self, trial_metrics, fps=60):
        """
        trial_metrics — список метрик всех попыток сессии.
        fps — capture_fps (используется для совместимости, но не влияет на расчёт).

        Возвращает dict или None (если нет хотя бы 2 пригодных попыток одной руки).
        """
        valid_trials = [
            t for t in trial_metrics
            if not t.get('insufficient_hand_data')
            and t.get('eligibility', {}).get('learning', False)
        ]
        if len(valid_trials) < 2:
            return None

        # ---- Разделение по руке ----
        by_hand = {}
        for t in valid_trials:
            by_hand.setdefault(t['hand_side'], []).append(t)

        per_hand_results = {}
        for hand_side, trials in by_hand.items():
            # ---- Группировка по условиям эксперимента ----
            cond_groups = self._group_trials_by_condition(trials)

            if len(cond_groups) == 1 and '__default__' in cond_groups:
                # Условий нет — считаем по всем попыткам руки
                res = self._compute_for_hand(trials)
                if res is None:
                    continue
                res['conditions'] = {'__default__': {'n_trials': len(trials)}}
                per_hand_results[hand_side] = res
            else:
                # Несколько условий — считаем отдельно по каждому
                per_condition = {}
                all_K, all_LR, all_stab = [], [], []
                total_valid = 0
                for cond, cond_trials in cond_groups.items():
                    res = self._compute_for_hand(cond_trials)
                    per_condition[cond] = res if res is not None else {
                        'status': 'insufficient_trials',
                        'n_trials': len(cond_trials),
                    }
                    if res is not None:
                        total_valid += res['num_valid_trials']
                        if res['adaptation_coefficient_K'] is not None:
                            all_K.append(res['adaptation_coefficient_K'])
                        if res['learning_rate'] is not None:
                            all_LR.append(res['learning_rate'])
                        if res['stability_index'] is not None:
                            all_stab.append(res['stability_index'])

                per_hand_results[hand_side] = {
                    'conditions': per_condition,
                    'n_conditions': len(cond_groups),
                    'adaptation_coefficient_K': float(np.mean(all_K)) if all_K else None,
                    'learning_rate': float(np.mean(all_LR)) if all_LR else None,
                    'stability_index': float(np.mean(all_stab)) if all_stab else None,
                    'num_valid_trials': total_valid,
                }

        if not per_hand_results:
            return None

        # ---- Агрегация по всем рукам ----
        def _mean_or_none(key):
            vals = [r[key] for r in per_hand_results.values()
                    if r.get(key) is not None and np.isfinite(r[key])]
            return float(np.mean(vals)) if vals else None

        total_valid = sum(r.get('num_valid_trials', 0) for r in per_hand_results.values())

        return {
            'status': 'ok',
            'per_hand': per_hand_results,
            'adaptation_coefficient_K': _mean_or_none('adaptation_coefficient_K'),
            'learning_rate': _mean_or_none('learning_rate'),
            'stability_index': _mean_or_none('stability_index'),
            'num_trials_used': total_valid,
        }