"""
colorizer.py — модуль цветизации чёрно-белых изображений.

Использует предобученную модель Zhang et al. (ECCV 2016)
«Colorful Image Colorization» через OpenCV DNN.

Архитектура: свёрточная нейросеть (CNN) в пространстве CIE Lab.
- Вход:  L-канал (яркость) изображения, нормализованный в [0, 1]
- Выход: предсказанные ab-каналы (цветность) в виде распределения по 313 цветовым бинам
- Финальный результат: LAB → BGR → PNG
"""

import cv2
import numpy as np
import os
from pathlib import Path

# Пути к файлам модели (относительно папки models/)
BASE_DIR = Path(__file__).parent / "models"
PROTOTXT  = BASE_DIR / "colorization_deploy_v2.prototxt"
MODEL     = BASE_DIR / "colorization_release_v2.caffemodel"
KERNEL    = BASE_DIR / "pts_in_hull.npy"


def load_model() -> cv2.dnn_Net:
    """Загружает модель цветизации Zhang et al. из файлов."""
    if not PROTOTXT.exists() or not MODEL.exists() or not KERNEL.exists():
        raise FileNotFoundError(
            "Файлы модели не найдены. Запустите download_model.py"
        )

    net = cv2.dnn.readNetFromCaffe(str(PROTOTXT), str(MODEL))

    # Загружаем центры кластерных точек и «вшиваем» в слои сети
    pts = np.load(str(KERNEL))
    pts = pts.transpose().reshape(2, 313, 1, 1).astype(np.float32)

    net.getLayer(net.getLayerId("class8_ab")).blobs = [pts]
    net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [
        np.full([1, 313], 2.606, dtype=np.float32)
    ]

    return net


# Загружаем модель один раз при импорте модуля
_net = None


def get_net() -> cv2.dnn_Net:
    global _net
    if _net is None:
        _net = load_model()
    return _net


def colorize_image(image_bytes: bytes) -> bytes:
    """
    Принимает байты изображения (чёрно-белого или цветного),
    возвращает байты цветного PNG.

    Алгоритм:
    1. Декодируем входное изображение, переводим в LAB
    2. Нормализуем L-канал (яркость) для подачи в сеть
    3. Прогоняем через CNN → получаем предсказанные ab-каналы
    4. Масштабируем ab обратно, собираем LAB, конвертируем в BGR
    5. Кодируем результат в PNG
    """
    net = get_net()

    # Декодируем изображение
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise ValueError("Не удалось декодировать изображение")

    # Конвертируем в LAB и нормализуем L-канал
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    img_l = img_lab[:, :, 0]           # L-канал [0..255]
    img_l_norm = img_l / 255.0 * 100   # перевод в диапазон [0..100]

    # Масштабируем до 224x224 для инференса
    img_l_rs = cv2.resize(img_l_norm, (224, 224))
    # ВАЖНО: модель обучена с вычитанием среднего L=50
    # Сеть ожидает L в диапазоне [-50, +50], а не [0, 100]
    blob = cv2.dnn.blobFromImage(img_l_rs - 50)

    net.setInput(blob)
    ab_pred = net.forward()[0, :, :, :].transpose(1, 2, 0)  # (H, W, 2)

    # Масштабируем ab обратно к исходному размеру
    h, w = img_bgr.shape[:2]
    ab_pred = cv2.resize(ab_pred, (w, h))

    # Сглаживаем ab-каналы bilateral-фильтром — убирает цветовые артефакты
    # на границах объектов, сохраняя структуру яркости
    ab_pred_a = cv2.bilateralFilter(ab_pred[:, :, 0], d=9, sigmaColor=75, sigmaSpace=75)
    ab_pred_b = cv2.bilateralFilter(ab_pred[:, :, 1], d=9, sigmaColor=75, sigmaSpace=75)
    ab_pred = np.stack([ab_pred_a, ab_pred_b], axis=2)

    # Коррекция красного смещения: сдвигаем ось 'a' на -10
    ab_pred[:, :, 0] -= 10

    # Умеренное усиление насыщенности
    SATURATION_BOOST = 1.1
    ab_pred = ab_pred * SATURATION_BOOST

    # Подавление цвета в тёмных областях:
    # очень тёмные пиксели (пальто, штаны) должны оставаться нейтральными,
    # а не получать тёплые артефакты от модели.
    # Создаём плавную маску: 0 = тёмный (подавить), 1 = светлый (сохранить)
    darkness_mask = np.clip(img_l_norm / 30.0, 0, 1)  # плавный переход [0..30] → [0..1]
    darkness_mask = darkness_mask[:, :, np.newaxis]    # (H, W, 1) для broadcast
    ab_pred = ab_pred * darkness_mask

    # Собираем итоговое LAB изображение
    # ВАЖНО: используем img_l_norm [0..100], а не img_l [0..255]
    # OpenCV COLOR_LAB2BGR с float32 ожидает L в диапазоне [0..100]
    result_lab = np.concatenate(
        (img_l_norm[:, :, np.newaxis], ab_pred), axis=2
    ).astype(np.float32)

    # LAB → BGR
    result_bgr = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
    result_bgr = np.clip(result_bgr, 0, 1)
    result_bgr = (result_bgr * 255).astype(np.uint8)

    # Кодируем в PNG и возвращаем байты
    success, buffer = cv2.imencode(".png", result_bgr)
    if not success:
        raise RuntimeError("Не удалось закодировать результат")

    return buffer.tobytes()
