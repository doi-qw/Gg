import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
import sys

# Подавляем логи
os.environ['GLOG_minloglevel'] = '2'
os.environ['GLOG_logtostderr'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Скачиваем модель, если её нет ---
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Скачиваю модель Hand Landmarker...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Модель загружена.")

# --- Настройка детектора ---
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

# --- Открываем видео ---
video_path = "1SGP4.mp4"  # поменяй на нужный файл
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# --- Выходное видео ---
out = cv2.VideoWriter(
    "debug_" + video_path,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)

print(f"Обработка {video_path}...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)

    annotated = frame.copy()

    if results.hand_landmarks:
        for hand_landmarks, handedness in zip(results.hand_landmarks, results.handedness):
            label = handedness[0].category_name  # 'Left' или 'Right'
            
            # Рисуем точки вручную (Tasks API не имеет draw_landmarks)
            h, w, _ = annotated.shape
            points = []
            for lm in hand_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                points.append((x, y))
                cv2.circle(annotated, (x, y), 3, (0, 255, 0), -1)
            
            # Соединяем точки линиями (упрощённо)
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),  # большой палец
                (0, 5), (5, 6), (6, 7), (7, 8),  # указательный
                (5, 9), (9, 10), (10, 11), (11, 12),  # средний
                (9, 13), (13, 14), (14, 15), (15, 16),  # безымянный
                (13, 17), (17, 18), (18, 19), (19, 20),  # мизинец
                (0, 17)  # основание
            ]
            for start, end in connections:
                if start < len(points) and end < len(points):
                    cv2.line(annotated, points[start], points[end], (0, 255, 0), 2)
            
            # Подпись
            x0, y0 = points[0]
            cv2.putText(
                annotated,
                label,
                (x0, y0 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    out.write(annotated)

cap.release()
out.release()
detector.close()
print(f"Готово: debug_{video_path}")

