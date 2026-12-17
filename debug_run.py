from motion_engine import MotionEngine

me = MotionEngine()
df, attempts = me.process_video(
    "1_stage_grandma_part_1.mp4",
    real_fps=240,
    output_csv="debug.csv"
)

print("Готово. Найдено попыток:", len(attempts))

