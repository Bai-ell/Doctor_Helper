"""
ML-логика: модель PneumoniaCNN, загрузка весов, предсказание и Grad-CAM.

Архитектура и параметры взяты из train-скрипта пользователя — менять только
вместе с переобучением, иначе load_state_dict упадёт по shape mismatch.
"""
from __future__ import annotations

import base64
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from django.conf import settings


# ---------- Архитектура (1-в-1 как в train) ----------
class PneumoniaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        self.fc1 = nn.Sequential(
            nn.Linear(256 * 3 * 3, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 512),
        )
        self.fc2 = nn.Linear(512, 2)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x


# ---------- Препроцессинг (тот же, что в обучении, без аугментаций) ----------
PREPROCESS = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

CLASSES = ["Normal", "Pneumonia"]

# Порог уверенности — ниже считаем "не уверен"
CONFIDENCE_THRESHOLD = 75.0

# Порог "это вообще рентген?". Рентген — grayscale, R≈G≈B,
# поэтому средний разброс по каналам близок к 0. У цветного фото — обычно >10.
XRAY_CHANNEL_STD_THRESHOLD = 8.0


def _looks_like_xray(pil_image: Image.Image) -> bool:
    """
    Грубая эвристика: настоящий рентген сохранён как greyscale, в RGB у него
    R, G, B почти равны. У обычной фотографии каналы заметно различаются.
    """
    arr = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
    # std между каналами на каждом пикселе, потом среднее
    channel_std = float(arr.std(axis=2).mean())
    return channel_std < XRAY_CHANNEL_STD_THRESHOLD


class Predictor:
    """
    Загружает модель один раз и держит её в памяти.
    Поток-безопасен через _lock — на dev-сервере хватает.
    """

    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Не найден файл весов модели: {model_path}. "
                "Положи PneumoniaClassification.pth в папку backend/model/"
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = PneumoniaCNN().to(self.device)
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self._lock = threading.Lock()

    # ---------- основной метод ----------
    def predict(self, pil_image: Image.Image) -> dict:
        """
        Возвращает:
        {
          prediction: "Pneumonia" | "Normal" | "Uncertain" | "NotXRay",
          confidence: float (%),
          probabilities: {normal: %, pneumonia: %},
          is_xray: bool,
          heatmap: "data:image/png;base64,..."
        }
        """
        # У Grad-CAM есть глобальное состояние (хуки, .backward),
        # поэтому сериализуем доступ.
        with self._lock:
            tensor = PREPROCESS(pil_image).unsqueeze(0).to(self.device)

            # --- forward + хуки на conv4 для Grad-CAM ---
            activations: list[np.ndarray] = []
            gradients: list[np.ndarray] = []

            def fwd_hook(_module, _input, output):
                activations.append(output.detach().cpu().numpy())

            def bwd_hook(_module, _grad_in, grad_out):
                gradients.append(grad_out[0].detach().cpu().numpy())

            h1 = self.model.conv4.register_forward_hook(fwd_hook)
            h2 = self.model.conv4.register_full_backward_hook(bwd_hook)

            try:
                logits = self.model(tensor)
                probs = F.softmax(logits, dim=1)[0]
                normal_pct = float(probs[0].item()) * 100.0
                pneumonia_pct = float(probs[1].item()) * 100.0
                pred_idx = int(torch.argmax(logits, dim=1).item())

                # backward по предсказанному классу
                self.model.zero_grad()
                logits[0, pred_idx].backward()
            finally:
                h1.remove()
                h2.remove()

            # --- собираем CAM ---
            grad = gradients[0][0]        # [256, 3, 3]
            act = activations[0][0]       # [256, 3, 3]
            weights = np.mean(grad, axis=(1, 2))
            cam = np.zeros(act.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * act[i]
            cam = np.maximum(cam, 0)
            if cam.max() != 0:
                cam = cam / cam.max()

            # --- накладываем на оригинал (224x224 BGR) ---
            original = np.array(pil_image.convert("RGB"))
            original = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
            original = cv2.resize(original, (224, 224))

            heatmap = cv2.resize(cam, (224, 224))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

            # --- кодируем в base64 ---
            ok, buf = cv2.imencode(".png", overlay)
            if not ok:
                raise RuntimeError("Не удалось закодировать heatmap в PNG")
            heatmap_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        # --- решающая логика ---
        is_xray = _looks_like_xray(pil_image)
        top_pct = max(normal_pct, pneumonia_pct)

        if not is_xray:
            verdict = "NotXRay"
        elif top_pct < CONFIDENCE_THRESHOLD:
            verdict = "Uncertain"
        else:
            verdict = CLASSES[pred_idx]

        return {
            "prediction": verdict,
            "confidence": round(top_pct, 2),
            "probabilities": {
                "normal": round(normal_pct, 2),
                "pneumonia": round(pneumonia_pct, 2),
            },
            "is_xray": is_xray,
            "heatmap": f"data:image/png;base64,{heatmap_b64}",
        }


# ---------- singleton ----------
_predictor: Predictor | None = None
_init_lock = threading.Lock()


def get_predictor() -> Predictor:
    """Ленивая инициализация: грузим модель один раз на процесс."""
    global _predictor
    if _predictor is None:
        with _init_lock:
            if _predictor is None:
                _predictor = Predictor(Path(settings.MODEL_PATH))
    return _predictor
