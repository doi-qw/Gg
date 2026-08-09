import numpy as np
import pandas as pd
from scipy.signal import detrend


class BiomechanicsEngine:

    @staticmethod
    def smooth(signal, window=9, poly=3):
        """Лёгкое сглаживание перед дифференцированием.

        Без этого jerk (третья производная позиции) взрывается на шуме
        трекинга landmark'ов, а не отражает реальное движение: дрожание
        координат на 1-2 пикселя между кадрами, поделённое на dt=1/240
        три раза подряд, даёт заоблачные числа вроде 99824, которые
        ничего не говорят о реальной биомеханике.
        """
        n = len(signal)
        if n < 5:
            return signal
        try:
            from scipy.signal import savgol_filter
            w = min(window, (n // 2) * 2 + 1)
            if w < 5:
                return signal
            poly_order = min(poly, w - 1)
            return savgol_filter(signal, w, poly_order)
        except Exception:
            return signal

    @staticmethod
    def compute_velocity(df, x_col, y_col, z_col=None, dt=1 / 60):
        """Вычисление скорости из координат с удалением тренда и сглаживанием"""
        x = detrend(df[x_col].values)
        y = detrend(df[y_col].values)
        x = BiomechanicsEngine.smooth(x)
        y = BiomechanicsEngine.smooth(y)

        dx = np.gradient(x, dt)
        dy = np.gradient(y, dt)
        if z_col:
            z = detrend(df[z_col].values)
            z = BiomechanicsEngine.smooth(z)
            dz = np.gradient(z, dt)
            return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        return np.sqrt(dx ** 2 + dy ** 2)

    @staticmethod
    def compute_acceleration(velocity, dt=1 / 60):
        v_smooth = BiomechanicsEngine.smooth(velocity)
        return np.gradient(v_smooth, dt)

    @staticmethod
    def compute_jerk(acceleration, dt=1 / 60):
        a_smooth = BiomechanicsEngine.smooth(acceleration)
        return np.gradient(a_smooth, dt)

    @staticmethod
    def compute_path_length(df, x_col, y_col):
        dx = np.diff(df[x_col].values)
        dy = np.diff(df[y_col].values)
        return np.sum(np.sqrt(dx ** 2 + dy ** 2))

    @staticmethod
    def compute_curvature(x, y):
        dx = np.gradient(x)
        dy = np.gradient(y)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        denom = (dx ** 2 + dy ** 2) ** (3 / 2)
        denom = np.where(denom == 0, 1e-9, denom)
        curvature = (dx * ddy - dy * ddx) / denom
        return curvature

    @staticmethod
    def compute_trajectory_entropy(x, y):
        """Энтропия траектории (мера хаотичности движения).

        Раньше при NaN в координатах (частая ситуация с hand-моделью)
        gradient давал NaN, probs > 0 незаметно выкидывал все значения
        (NaN > 0 всегда False в numpy), и функция тихо возвращала 0 —
        неотличимо от «движения не было». Теперь NaN отфильтровываются
        явно до вычислений, а не после.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = ~(np.isnan(x) | np.isnan(y))
        if np.sum(mask) < 5:
            return 0
        x, y = x[mask], y[mask]

        vel = np.sqrt(np.gradient(x) ** 2 + np.gradient(y) ** 2)
        total = np.sum(vel)
        if total == 0 or np.isnan(total):
            return 0
        probs = vel / total
        probs = probs[probs > 0]
        if len(probs) == 0:
            return 0
        return -np.sum(probs * np.log(probs))

    def extract_metrics(self, df, attempts, fps=60):
        """Извлекает метрики для всех 21 точек и для каждой попытки"""
        dt = 1 / fps

        landmark_indices = list(range(21))

        all_metrics = []

        for attempt in attempts:
            start = attempt['start_frame']
            end = attempt['end_frame']
            hand_side = attempt['hand_side']
            attempt_data = df.iloc[start:end].copy()

            if len(attempt_data) < 10:
                continue

            metrics = {
                'attempt_id': len(all_metrics),
                'hand_side': hand_side,
                'duration': attempt['duration']
            }

            point_metrics = {}
            wrist_velocity_timeseries = None  # для tremor-анализа этой попытки

            for idx in landmark_indices:
                x_col = f'x_{idx}_{hand_side}'
                y_col = f'y_{idx}_{hand_side}'

                if x_col not in attempt_data.columns:
                    continue

                vis_col = f'visibility_{idx}_{hand_side}'
                if vis_col in attempt_data.columns:
                    valid = attempt_data[vis_col] > 0.3
                    if np.sum(valid) < 10:
                        continue
                    x_vals = attempt_data.loc[valid, x_col].values
                    y_vals = attempt_data.loc[valid, y_col].values
                else:
                    x_vals = attempt_data[x_col].values
                    y_vals = attempt_data[y_col].values

                mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
                if np.sum(mask) < 10:
                    continue

                x_clean = x_vals[mask]
                y_clean = y_vals[mask]

                vel = self.compute_velocity(
                    pd.DataFrame({x_col: x_clean, y_col: y_clean}),
                    x_col, y_col, dt=dt
                )

                acc = self.compute_acceleration(vel, dt=dt)
                jerk = self.compute_jerk(acc, dt=dt)
                curvature = self.compute_curvature(x_clean, y_clean)

                point_key = f'landmark_{idx}'
                point_metrics[point_key] = {
                    'mean_vel': np.mean(vel) if len(vel) > 0 else 0,
                    'std_vel': np.std(vel) if len(vel) > 0 else 0,
                    'max_vel': np.max(vel) if len(vel) > 0 else 0,
                    'mean_acc': np.mean(acc) if len(acc) > 0 else 0,
                    'mean_jerk': np.mean(np.abs(jerk)) if len(jerk) > 0 else 0,
                    'path_length': self.compute_path_length(
                        pd.DataFrame({x_col: x_clean, y_col: y_clean}),
                        x_col, y_col
                    ),
                    'mean_curvature': np.mean(np.abs(curvature)) if len(curvature) > 0 else 0
                }

                # landmark 0 = запястье — сохраняем полный временной ряд
                # скорости для tremor_engine (тремору нужен реальный ряд
                # отсчётов, а не одно усреднённое число на попытку)
                if idx == 0:
                    wrist_velocity_timeseries = vel

            if point_metrics:
                all_vels = [pm['mean_vel'] for pm in point_metrics.values()]
                all_std_vels = [pm['std_vel'] for pm in point_metrics.values()]
                all_jerks = [pm['mean_jerk'] for pm in point_metrics.values()]

                metrics.update({
                    'mean_velocity_all_landmarks': np.mean(all_vels) if all_vels else 0,
                    'std_velocity_all_landmarks': np.mean(all_std_vels) if all_std_vels else 0,
                    'mean_jerk_all_landmarks': np.mean(all_jerks) if all_jerks else 0,
                    'trajectory_entropy': self.compute_trajectory_entropy(
                        attempt_data[f'x_0_{hand_side}'].values,
                        attempt_data[f'y_0_{hand_side}'].values
                    ),
                    'point_metrics': point_metrics,
                    'wrist_velocity_timeseries': (
                        wrist_velocity_timeseries.tolist()
                        if wrist_velocity_timeseries is not None else []
                    )
                })
            else:
                # Раньше в этом случае metrics просто не получал эти ключи,
                # а downstream-код тихо подставлял .get(key, 0) — попытка
                # с нулевыми данными выглядела так же, как попытка с
                # реально нулевым движением. Теперь помечаем явно.
                metrics['insufficient_hand_data'] = True
                print(f"  ⚠️  Попытка {metrics['attempt_id']} (hand={hand_side}): "
                      f"недостаточно валидных точек по пальцам руки для метрик. "
                      f"Проверь видео на этом интервале.")

            all_metrics.append(metrics)

        return all_metrics

