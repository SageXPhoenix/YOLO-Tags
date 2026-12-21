from pathlib import Path
from ultralytics import YOLO
import cv2
import torch
import time
import math


# ==================================================
# 1. Настройка путей
# ==================================================

project_dir = Path(__file__).resolve().parent

# Веса обученной модели
model_path = project_dir / "best.pt"

# Исходное видео
video_path = project_dir / "TestVideo.avi"


# ==================================================
# 2. Настройки модели
# ==================================================

IMAGE_SIZE = 2048
CONFIDENCE = 0.15
PLAYBACK_SPEED = 1.0


# ==================================================
# 3. Проверка файлов
# ==================================================

if not model_path.exists():
    raise FileNotFoundError(
        f"Не найдена модель: {model_path}"
    )

if not video_path.exists():
    raise FileNotFoundError(
        f"Не найдено видео: {video_path}"
    )


# ==================================================
# 4. Загрузка модели
# ==================================================

device = 0 if torch.cuda.is_available() else "cpu"

if device == 0:
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Используется CPU")

model = YOLO(str(model_path))

print("Модель загружена:", model_path)
print("Классы модели:", model.names)


# ==================================================
# 5. Открытие видео
# ==================================================

video = cv2.VideoCapture(str(video_path))

if not video.isOpened():
    raise RuntimeError("Не удалось открыть видео")

fps = video.get(cv2.CAP_PROP_FPS)

if not math.isfinite(fps) or fps <= 0:
    fps = 25.0

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

print("Разрешение:", width, "x", height)
print("FPS:", fps)
print("Количество кадров:", total_frames)


# ==================================================
# 6. Создание окна
# ==================================================

window_name = "YOLOv8 - Clothing Tag Detection"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1400, 800)


# ==================================================
# 7. Обработка видео
# ==================================================

try:
    while True:

        start_time = time.perf_counter()

        success, frame = video.read()

        if not success:
            break

        # Предсказание нейросети
        results = model.predict(
            frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=device,
            verbose=False,
        )

        # Отрисовка найденных бирок
        annotated_frame = results[0].plot(
            line_width=3,
            labels=True,
            conf=True,
        )

        # Количество найденных бирок
        tags_count = len(results[0].boxes)

        # Скорость обработки
        elapsed = time.perf_counter() - start_time

        processing_fps = 1 / max(elapsed, 1e-6)

        # Информация на экране
        info = [
            f"FPS: {processing_fps:.1f}",
            f"Tags: {tags_count}",
            f"Speed: {PLAYBACK_SPEED:.2f}x",
        ]

        for i, text in enumerate(info):

            cv2.putText(
                annotated_frame,
                text,
                (30, 60 + i * 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )

        # Отображение видео
        cv2.imshow(window_name, annotated_frame)

        # Регулировка скорости воспроизведения
        elapsed = time.perf_counter() - start_time

        delay = max(
            1,
            int((1 / (fps * PLAYBACK_SPEED) - elapsed) * 1000)
        )

        key = cv2.waitKey(delay) & 0xFF

        # Выход
        if key in (ord("q"), 27):
            break

        # Пауза
        if key == 32:

            while True:

                pause_key = cv2.waitKey(50) & 0xFF

                if pause_key == 32:
                    break

                if pause_key in (ord("q"), 27):
                    raise KeyboardInterrupt

                if cv2.getWindowProperty(
                    window_name, cv2.WND_PROP_VISIBLE
                ) < 1:
                    raise KeyboardInterrupt

        # Замедление
        if key == ord("a"):
            PLAYBACK_SPEED = max(
                0.125, PLAYBACK_SPEED / 2
            )

        # Ускорение
        if key == ord("d"):
            PLAYBACK_SPEED = min(
                4.0, PLAYBACK_SPEED * 2
            )

        # Восстановление обычной скорости
        if key == ord("s"):
            PLAYBACK_SPEED = 1.0

        # Закрытие окна мышкой
        if cv2.getWindowProperty(
            window_name, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

except KeyboardInterrupt:
    pass

finally:
    video.release()
    cv2.destroyAllWindows()

print("Просмотр завершён")