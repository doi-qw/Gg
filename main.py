import os
import sys
import warnings
import argparse
from pathlib import Path

# ============================================================
# 1. ПОЛНОЕ ПОДАВЛЕНИЕ ЛОГОВ MEDIAPIPE (все известные переменные)
# ============================================================
os.environ['GLOG_logtostderr'] = '0'
os.environ['GLOG_minloglevel'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GRPC_TRACE'] = ''
warnings.filterwarnings('ignore')

# ============================================================
# 2. ИМПОРТЫ ТВОИХ МОДУЛЕЙ
# ============================================================
from motion_engine import MotionEngine
from biomechanics_engine import BiomechanicsEngine
from tremor_engine import TremorEngine
from learning_engine import LearningEngine
from diagnostic_reporter import DiagnosticReporter

# ============================================================
# 3. ПАРСИНГ АРГУМЕНТОВ КОМАНДНОЙ СТРОКИ
# ============================================================
parser = argparse.ArgumentParser(
    description="Анализ видео по протоколу Motor Analysis Engine v3",
    epilog=(
        "Примеры:\n"
        "  Одно видео:   python main.py 1SGP1.mp4\n"
        "  Две попытки:  python main.py 1SGP1.mp4 1SGP2.mp4\n"
        "  (порядок важен! первое видео = первая попытка, второе = вторая —\n"
        "   K и скорость обучения считаются между первым и вторым файлом)"
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument(
    "videos",
    nargs="+",
    help="Один или несколько видеофайлов, В ПОРЯДКЕ ПОПЫТОК "
         "(например: 1SGP1.mp4 1SGP2.mp4)"
)
parser.add_argument(
    "--fps",
    type=int,
    default=240,
    help="Реальный FPS видео (по умолчанию: 240)"
)
parser.add_argument(
    "--subject",
    type=str,
    default="Unknown",
    help="Имя испытуемого (для отчёта)"
)
parser.add_argument(
    "--multi-attempt",
    action="store_true",
    help="Укажи этот флаг, если видео НЕ обрезаны вручную под одну "
         "попытку на файл (несколько попыток подряд в одном видео). "
         "По умолчанию скрипт считает, что каждый файл = ровно одна "
         "попытка."
)
args = parser.parse_args()

# ============================================================
# 4. ПРОВЕРКА ФАЙЛОВ
# ============================================================
missing = [v for v in args.videos if not os.path.exists(v)]
if missing:
    print(f"❌ Ошибка: файлы не найдены: {', '.join(missing)}")
    print(f"   Проверь, что файлы лежат в папке: {os.getcwd()}")
    sys.exit(1)

print("\n" + "=" * 60)
print("MOTOR ANALYSIS ENGINE v3")
print("Анализ двигательного профиля")
print("=" * 60)
print(f"\n📹 Видео ({len(args.videos)}, в порядке попыток):")
for i, v in enumerate(args.videos, 1):
    print(f"   {i}. {v}")
print(f"👤 Испытуемый: {args.subject}")
print(f"⚡ FPS: {args.fps}")
print(f"🔧 Режим: {'несколько попыток на файл' if args.multi_attempt else 'одна попытка на файл'}")
print("\n" + "-" * 60)

# ============================================================
# 5. ЗАПУСК АНАЛИЗА
# ============================================================
reporter = DiagnosticReporter()
report = reporter.generate_report(
    args.videos,
    args.subject,
    real_fps=args.fps,
    single_attempt=not args.multi_attempt
)

# ============================================================
# 6. ВЫВОД РЕЗУЛЬТАТОВ
# ============================================================
print("\n" + "=" * 60)
print("РЕЗУЛЬТАТЫ АНАЛИЗА")
print("=" * 60)

print(f"\n--- {report['subject']} ---")
print(f"  Видео: {', '.join(os.path.basename(v) for v in args.videos)}")
print(f"  Всего попыток: {report['total_attempts']}")

HAND_NAMES = {0: 'левая', 1: 'правая'}

if report['total_attempts'] > 0:
    print("\n  --- По каждой попытке отдельно ---")
    for a in report['attempts']:
        hand_name = HAND_NAMES.get(a.get('hand_side'), '?')
        video_name = os.path.basename(a.get('source_video', '?'))
        if a.get('insufficient_hand_data'):
            print(f"  [{video_name}] рука={hand_name}: недостаточно данных по пальцам")
            continue
        tremor = a.get('tremor')
        tremor_str = ""
        if tremor:
            tremor_str = (f" | тремор={tremor['dominant_frequency']:.2f}Гц "
                           f"(парк={tremor['power_parkinsonian']:.4f}/"
                           f"норма={tremor['power_physiological']:.4f})")
        print(f"  [{video_name}] рука={hand_name} | "
              f"скорость={a.get('mean_velocity_all_landmarks', 0):.4f} | "
              f"jerk={a.get('mean_jerk_all_landmarks', 0):.2f} | "
              f"энтропия={a.get('trajectory_entropy', 0):.4f} | "
              f"длительность={a.get('duration', 0):.2f}с"
              f"{tremor_str}")

    print("\n  --- Средние по всем попыткам ---")
    print(f"  Средняя скорость: {report['motor_profile']['mean_velocity_across_attempts']:.4f}")
    print(f"  Средний Jerk: {report['motor_profile']['mean_jerk_across_attempts']:.4f}")
    print(f"  Энтропия траектории: {report['motor_profile']['mean_trajectory_entropy']:.4f}")

    print("\n  --- Адаптация / обучение (по руке, попытка 1 -> попытка 2 этой же руки) ---")
    per_hand = report.get('per_hand_learning', {})
    if per_hand:
        for hand_side, res in per_hand.items():
            hand_name = HAND_NAMES.get(hand_side, str(hand_side))
            print(f"  {hand_name} рука (n={res['num_trials_used']} попыток использовано): "
                  f"K={res['adaptation_coefficient_K']:.2f}%  "
                  f"скорость обучения={res['learning_rate']:.2f}%  "
                  f"индекс стабильности={res['stability_index']:.4f}")
    else:
        print("  ℹ️  Нет ни одной руки с 2+ валидными попытками — K и "
              "скорость обучения не посчитаны для этого запуска.")

    print(f"\n  Тремор (усреднён по всем попыткам):")
    print(f"    Доминирующая частота: {report['tremor']['dominant_frequency']:.2f} Гц")
    print(f"    Мощность 3-7 Гц (паркинсон): {report['tremor']['power_parkinsonian']:.4f}")
    print(f"    Мощность 8-12 Гц (норма): {report['tremor']['power_physiological']:.4f}")
    print(f"    Отношение парк/норма: {report['tremor']['tremor_ratio']:.2f}")
else:
    print("  ⚠️  Попыток не обнаружено. Проверь видео.")

print("\n" + "=" * 60)
print("Анализ завершён")
print("=" * 60)
