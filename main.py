"""
main.py — Motor Analysis Engine v3.1
Примеры:
python main.py clip.mp4 --fps 240 --hand right
python main.py a.mp4 b.mp4 --fps 240 --hand right --overlay --diagnostic-overlay --out-dir results
python main.py clip.mp4 --fps 240 --hand right --no-cache
python main.py clip.mp4 --fps 240 --hand right --segments phases.json
"""
import os
import sys
import argparse
import logging
import warnings
from pathlib import Path

os.environ.setdefault('GLOG_logtostderr', '0')
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('GRPC_VERBOSITY', 'ERROR')
warnings.simplefilter('default')

HAND_NAMES = {0: 'левая', 1: 'правая'}


def fmt(v, spec='.4f', unit=''):
    if v is None:
        return 'n/a'
    try:
        if v != v:
            return 'n/a'
        # Если число очень маленькое (но не ноль), показываем научный формат
        if abs(float(v)) < 0.001 and float(v) != 0.0:
            return format(float(v), '.2e') + unit
        return format(float(v), spec) + unit
    except (TypeError, ValueError):
        return str(v)


def setup_logging(log_dir, verbose):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger('motor')
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    fh = logging.FileHandler(Path(log_dir) / 'motor.log', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.DEBUG if verbose else logging.WARNING)
    ch.setFormatter(logging.Formatter('  [%(levelname)s] %(name)s: %(message)s'))
    root.addHandler(fh)
    root.addHandler(ch)
    return Path(log_dir) / 'motor.log'


def build_parser():
    p = argparse.ArgumentParser(description="Motor Analysis Engine v3.1")
    p.add_argument("videos", nargs="+", help="Видеофайлы В ПОРЯДКЕ ПОПЫТОК")
    p.add_argument("--fps", type=float, default=None, help="Реальный FPS СЪЁМКИ камеры.")
    p.add_argument("--subject", default="Unknown", help="Имя/ID испытуемого")
    p.add_argument("--hand", choices=['left', 'right', 'both', 'auto'], default='auto',
                   help="Анатомическая сторона руки.")
    p.add_argument("--no-swap-handedness", action="store_true",
                   help="Не переставлять метки Left/Right MediaPipe.")
    p.add_argument("--multi-attempt", action="store_true",
                   help="Несколько попыток в одном файле.")
    p.add_argument("--effort", choices=['fast', 'normal', 'max'], default='normal',
                   help="fast / normal / max.")
    p.add_argument("--overlay", action="store_true", help="Видео с оверлеем.")
    p.add_argument("--diagnostic-overlay", action="store_true", help="Диагностический оверлей.")
    p.add_argument("--no-cache", action="store_true", help="Отключить кэш.")
    p.add_argument("--out-dir", default=None, help="Папка для результатов.")
    p.add_argument("--segments", default=None, help="Путь к JSON-файлу ручной разметки фаз.")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    log_path = setup_logging(args.log_dir, args.verbose)

    missing = [v for v in args.videos if not os.path.exists(v)]
    if missing:
        print(f"❌ Файлы не найдены: {', '.join(missing)}\n   Текущая папка: {os.getcwd()}")
        return 1

    from diagnostic_reporter import DiagnosticReporter
    from overlay_renderer import render_overlay_video
    from motion_engine import ModelError

    print("\n" + "=" * 60 + "\nMOTOR ANALYSIS ENGINE v3.1\n" + "=" * 60)
    print(f"\n📹 Видео ({len(args.videos)}, по порядку попыток):")
    for i, v in enumerate(args.videos, 1):
        print(f"   {i}. {v}")
    print(f"👤 Испытуемый: {args.subject}")
    print(f"⚡ FPS съёмки: {args.fps if args.fps else 'не задан (шкала времени НЕ подтверждена)'}")
    print(f"✋ Рука: {args.hand}" + ("   ⚠️ авто-выбор ненадёжен, задай --hand" if args.hand == 'auto' else ""))
    print(f"🔧 Режим: {'несколько попыток на файл' if args.multi_attempt else 'одна попытка на файл'}   "
          f"effort={args.effort}   cache={'off' if args.no_cache else 'on'}   лог: {log_path}")
    print("\n" + "-" * 60)

    # ---- Ручная разметка фаз ----
    manual_segments = None
    if args.segments and os.path.exists(args.segments):
        import json
        with open(args.segments, 'r', encoding='utf-8') as f:
            manual_segments = json.load(f)
        print(f"📋 Загружена ручная разметка фаз: {args.segments}")
    elif args.segments:
        print(f"⚠️  Файл разметки не найден: {args.segments} — продолжаю без ручной разметки.")

    try:
        report = DiagnosticReporter().generate_report(
            args.videos, args.subject, real_fps=args.fps, single_attempt=not args.multi_attempt,
            effort=args.effort, target_hand=args.hand, use_cache=not args.no_cache,
            swap_handedness=not args.no_swap_handedness, out_dir=args.out_dir,
            manual_segments=manual_segments)
    except ModelError as e:
        print(f"❌ {e}")
        return 2

    # ---- Генерация оверлея с фазами ----
    if (args.overlay or args.diagnostic_overlay) and report.get('raw_data'):
        print("\n" + "-" * 60 + "\nГенерация видео с оверлеем...")
        for video_path, raw in zip(args.videos, report['raw_data']):
            if raw is None:
                continue
            df, attempts = raw
            # Собираем фазы из метрик (phases_abs уже абсолютные индексы)
            phases_for_overlay = {}
            for a in report['attempts']:
                if a.get('source_video') == video_path and a.get('phases_abs'):
                    for k, v in a['phases_abs'].items():
                        phases_for_overlay[k] = v
            out = Path(video_path).stem + ("_diag_overlay.mp4" if args.diagnostic_overlay else "_overlay.mp4")
            print(f"  {video_path} -> {out}  (фаз: {len(phases_for_overlay)})")
            render_overlay_video(video_path, df, out, attempts=attempts,
                                 phases=phases_for_overlay, diagnostic=args.diagnostic_overlay)

    # ------------------------------ вывод ------------------------------
    print("\n" + "=" * 60 + "\nРЕЗУЛЬТАТЫ АНАЛИЗА\n" + "=" * 60)
    print(f"\n--- {report['subject']} ---")
    print(f"  Видео: {', '.join(os.path.basename(v) for v in args.videos)}")
    print(f"  Всего попыток: {report['total_attempts']}")

    for s in report['skipped_attempts']:
        print(f"  ⚠️  Пропущена попытка {s['attempt_id']} ({os.path.basename(s['source_video'])}): {s['reason']}")

    if report['total_attempts'] == 0:
        print("  ⚠️  Попыток не обнаружено. Проверь видео, --hand и отчёт качества выше.")
    else:
        print("\n  --- По каждой попытке отдельно ---")
        for a in report['attempts']:
            hand = HAND_NAMES.get(a.get('hand_side'), '?')
            vid = os.path.basename(a.get('source_video', '?'))
            if a.get('insufficient_hand_data'):
                print(f"  [{vid}] #{a['attempt_id']} рука={hand}: недостаточно непрерывных измеренных данных")
                continue

            tr = a.get('tremor')
            tr_s = (f" | полосы: 3-7Гц={fmt(tr['power_band_3_7'])} 8-12Гц={fmt(tr['power_band_8_12'])} "
                    f"f_dom={fmt(tr['dominant_frequency'], '.2f', ' Гц')}") if tr else \
                   f" | тремор: n/a ({a.get('tremor_skipped', 'нет данных')})"

            print(f"  [{vid}] #{a['attempt_id']} рука={hand} | скорость={fmt(a.get('mean_velocity_all_landmarks'))} | "
                  f"σ={fmt(a.get('std_velocity_all_landmarks'))} | покрытие={fmt(a.get('wrist_coverage', 0) * 100, '.0f', '%')} | "
                  f"скачков={a.get('wrist_jumps_rejected', 0)} | jerk={fmt(a.get('mean_jerk_all_landmarks'), '.2f')} | "
                  f"энтропия={fmt(a.get('trajectory_entropy'))} | длит.={fmt(a.get('duration'), '.2f', 'с')}{tr_s}")

            # Фазы
            ph = a.get('phases_abs') or {}
            if ph:
                ph_str = " | фазы: " + " ".join(
                    f"{k}={v[1]-v[0]}кд" for k, v in ph.items())
                print(f"      {ph_str}")

            # Метрики по фазам
            pm = a.get('phase_metrics') or {}
            for k, v in pm.items():
                print(f"      [{k}] v={fmt(v['mean_vel'])} jerk={fmt(v['mean_jerk'], '.1f')} "
                      f"t={fmt(v['duration'], '.2f', 'с')}")

            gm = a.get('group_metrics') or {}
            print("      по группам (скорость): " + ", ".join(
                f"{g}={fmt(v['mean_vel']) if v else 'n/a'}" for g, v in gm.items()))

        mp_ = report['motor_profile']
        print(f"\n  --- Средние по пригодным попыткам (n={mp_['n_trials_used']}) ---")
        print(f"  Средняя скорость: {fmt(mp_['mean_velocity_across_attempts'])}")
        print(f"  Средний jerk: {fmt(mp_['mean_jerk_across_attempts'])}")
        print(f"  Энтропия траектории: {fmt(mp_['mean_trajectory_entropy'])}")

        print("\n  --- Адаптация / обучение (по руке) ---")
        per_hand = report.get('per_hand_learning', {})
        if per_hand:
            for hs, res in per_hand.items():
                print(f"  {HAND_NAMES.get(hs, hs)} рука (n={res.get('num_trials_used', '?')}): "
                      f"K={fmt(res.get('adaptation_coefficient_K'), '.2f', '%')} "
                      f"скорость обучения={fmt(res.get('learning_rate'), '.2f', '%')} "
                      f"индекс стабильности={fmt(res.get('stability_index'))}")
        else:
            print("  n/a — нужно ≥2 пригодные попытки одной руки.")

        t = report['tremor']
        print("\n  Тремор (спектральные полосы):")
        if t['status'] == 'ok':
            print(f"    попыток использовано: {t['n_trials_used']}   f_dom: {fmt(t['dominant_frequency'], '.2f', ' Гц')}")
            print(f"    Мощность 3-7 Гц: {fmt(t['power_band_3_7'])}   8-12 Гц: {fmt(t['power_band_8_12'])}   "
                  f"отношение: {fmt(t['band_power_ratio'], '.2f')}")
        else:
            print(f"    n/a — {t.get('reason', 'нет данных')}")

    # ---- Measurement Confidence ----
    mc = report.get('measurement_confidence', {})
    if mc:
        print("\n  --- Measurement Confidence (каким метрикам можно доверять) ---")
        summary = mc.get('summary', {})
        for metric_name, s in summary.items():
            status = "✅" if s['eligible_trials'] > 0 else "❌"
            print(f"    {status} {metric_name}: {s['eligible_trials']}/{s['total']} попыток eligible")
            if s.get('reasons'):
                for r in s['reasons'][:3]:
                    print(f"       - {r}")

        session = mc.get('session', {})
        if session:
            print("\n  Сессионный вердикт:")
            for metric_name, ok in session.items():
                print(f"    {metric_name}: {'можно доверять' if ok else 'НЕЛЬЗЯ доверять'}")

    print("\n" + "=" * 60 + "\nАнализ завершён\n" + "=" * 60)
    return 0


if __name__ == '__main__':
    sys.exit(main())
