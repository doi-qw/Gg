"""
config.py — единые константы допуска для всего пайплайна.
Импортируется всеми модулями, чтобы не было рассинхрона порогов.
v4.3: добавлены параметры фаз (phase_engine) и трекинга кружки (cup_tracking_engine).
"""

# ---- Кинематика ----
V_MAX = 10.0                         # высот кадра / с — порог отсева телепортов
MIN_RUN_SEC = 0.25                   # мин. длительность непрерывного куска для кинематики
MIN_RUN_FRAMES_FLOOR = 10
MIN_COVERAGE = 0.70
MIN_KINEMATICS_SEC = 1.0

# ---- Тремор ----
MIN_TREMOR_SEC = 4.0                 # мин. СУММАРНАЯ длительность валидных кусков
MIN_TREMOR_SEGMENT_SEC = 1.5         # мин. длительность ОДНОГО непрерывного куска
TREMOR_HP_HZ = 2.0                   # ФВЧ перед спектром
TREMOR_HP_ORDER = 4
TREMOR_BAND_PARKINSONIAN = (3.0, 7.0)
TREMOR_BAND_PHYSIOLOGICAL = (8.0, 12.0)
TREMOR_SEARCH_BAND = (3.0, 12.0)
TREMOR_PSD_NPERSEG = 1024
TREMOR_PSD_NOVERLAP = 512
# Тремор считается ТОЛЬКО по фазам удержания (hold), если они найдены.
# Если фаз нет — fallback на все непрерывные куски попытки.
TREMOR_PHASES_WHITELIST = ('hold',)

# ---- Measurement Confidence ----
MIN_MEASURED_FRACTION_KINEMATICS = 0.70
MIN_MEASURED_FRACTION_TREMOR = 0.90
MIN_MEASURED_FRACTION_LEARNING = 0.70
MIN_CONTINUOUS_SEC_KINEMATICS = 1.0
MIN_CONTINUOUS_SEC_TREMOR = 4.0
MIN_CONTINUOUS_SEC_LEARNING = 1.0

# ---- Сглаживание ----
SMOOTH_WINDOW = 9
SMOOTH_POLY = 3
HAMPSEL_HALF_WINDOW = 5
HAMPSEL_N_SIGMAS = 3.0
# Сглаживание для фазовой детекции (макро-движение, окно в секундах)
PHASE_SMOOTH_SEC = 0.4
PHASE_MIN_AMPLITUDE = 0.05           # мин. амплитуда подъёма (высоты кадра) для наличия фаз
PHASE_START_FRAC = 0.15              # порог начала движения от базовой линии
PHASE_HOLD_FRAC = 0.60               # порог входа в зону удержания
PHASE_MIN_SEC = 0.3                  # мин. длительность фазы, иначе схлопывается

# ---- Кости (MediaPipe Hand Landmarker) ----
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
BONE_LOCAL_WINDOW_SEC = 1.0
BONE_LOCAL_TOLERANCE = 0.50
BOUNDS_MARGIN = 0.05

# ---- Группы точек ----
LANDMARK_GROUPS = {
    'wrist':         [0],
    'palm':          [1, 5, 9, 13, 17],
    'thumb':         [2, 3, 4],
    'index':         [6, 7, 8],
    'other_fingers': [10, 11, 12, 14, 15, 16, 18, 19, 20],
}

# ---- Единицы ----
UNITS_2D = 'frame_heights_per_s'
USE_Z = False

# ---- MediaPipe: пороги видимости и гейты ----
POSE_VIS_MIN = 0.30
POSE_GATE = 0.20
LAST_GATE_BASE = 0.10
LAST_GATE_PER_SEC = 3.0
LAST_GATE_MAX = 0.35
LAST_TTL_SEC = 1.0
LABEL_MISMATCH_PENALTY = 0.15
UNCERTAIN_BASE_COST = 2.0
DUPLICATE_WRIST_DIST = 0.03
ROI_MIN_PX = 48
ROI_TARGET_PX = 384

# ---- Параметры проверки сетки (кадровые флаги) ----
SCALE_MIN_REL = 0.4
SCALE_MAX_REL = 2.0
SPREAD_MAX_REL = 3.0

# ---- Трекинг кружки (cup_tracking_engine) ----
CUP_TEMPLATE_W = 96                  # ширина шаблона в пикселях
CUP_SEARCH_MARGIN = 0.35             # зона поиска вокруг предсказания (доля кадра)
CUP_MATCH_THRESHOLD = 0.35           # min score matchTemplate (TM_CCOEFF_NORMED)
CUP_SCALES = (0.7, 0.85, 1.0, 1.2, 1.45)   # масштабирование шаблона
CUP_FALLBACK_TO_PALM = True          # при потере кружки — позиция = центр ладони
CUP_SLIP_VEL_DIFF = 0.08             # высот/с — рука и кружка расходятся => проскальзывание
CUP_MIN_AREA_FRAC = 0.0002           # мин. площадь кружки относительно кадра

# ---- Источник координат (коды для оверлея) ----
SRC_NONE       = 0
SRC_FULL       = 1
SRC_ROI        = 2
SRC_ROI_CLAHE  = 3
SRC_ROI_GAMMA  = 4
SRC_ROI_SHARP  = 5
SRC_REVERSE    = 6
SRC_ESTIMATED  = 7
ROI_SOURCES = (SRC_ROI, SRC_ROI_CLAHE, SRC_ROI_GAMMA, SRC_ROI_SHARP)

# ---- Статусы HandTrack ----
ST_NONE = 0
ST_TRACKED = 1
ST_UNCERTAIN = 2
ST_OCCLUDED = 3
ST_LOST = 4
ST_REACQUIRED = 5
ST_INVALID = 6
STATUS_NAMES = {
    ST_NONE: 'NONE', ST_TRACKED: 'TRACKED', ST_UNCERTAIN: 'UNCERTAIN',
    ST_OCCLUDED: 'OCCLUDED', ST_LOST: 'LOST', ST_REACQUIRED: 'REACQUIRED',
    ST_INVALID: 'INVALID'
}
MEASURABLE_STATUSES = (ST_TRACKED, ST_REACQUIRED)

# ---- Причины кадровой отбраковки ----
REJ_OK = 0
REJ_SCALE = 1
REJ_SPREAD = 2
REJ_JUMP = 3
REJ_NONFINITE = 4
REJ_NAMES = {0: 'ok', 1: 'scale', 2: 'spread', 3: 'jump', 4: 'nonfinite'}

# ---- Ступени ROI ----
ROI_STEPS_NORMAL = [('base', 1.0, False, False, SRC_ROI)]
ROI_STEPS_MAX = [
    ('base',       1.0, False, False, SRC_ROI),
    ('clahe',      1.0, True,  False, SRC_ROI_CLAHE),
    ('gamma',      1.0, False, True,  SRC_ROI_GAMMA),
    ('sharp',      1.0, False, False, SRC_ROI_SHARP),
    ('scale_up',   1.5, False, False, SRC_ROI),
    ('scale_down', 0.7, False, False, SRC_ROI),
]

# ---- Сегментация фаз (reach / hold / return) ----
V_LIFT_START = 0.05
V_HOLD_MAX = 0.02
V_RETURN_END = 0.04
HOLD_MIN_SEC = 0.5
HOLD_SEARCH_WINDOW_SEC = 2.0

# ---- Фокус LearningEngine ----
LEARNING_LANDMARK_GROUPS = {
    'wrist': [0],
    'pinch': [4, 8],
}