# Backend для AI Pneumonia Detection

Django-сервер, который грузит твою PyTorch-модель `PneumoniaClassification.pth`,
прогоняет рентгеновский снимок через `PneumoniaCNN`, считает Grad-CAM по
последнему conv-слою и возвращает фронту JSON с предсказанием и тепловой картой
в base64.

## Структура

```
backend/
├── manage.py
├── requirements.txt
├── core/                  # настройки Django (settings/urls/wsgi)
├── api/
│   ├── ml.py              # PneumoniaCNN + Predictor (грузит модель, делает Grad-CAM)
│   ├── views.py           # /api/predict, /api/health
│   └── urls.py
└── model/
    └── PneumoniaClassification.pth   ← положи сюда веса
```

## Запуск (первый раз)

```bash
cd backend

# виртуальное окружение
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# зависимости
pip install -r requirements.txt

# положи .pth-файл сюда:
#   backend/model/PneumoniaClassification.pth

# запуск
python manage.py runserver 8000
```

Сервер слушает на `http://localhost:8000`.

## Эндпоинты

### `GET /api/health`

Проверка что всё живо:

```bash
curl http://localhost:8000/api/health
# {"status": "ok", "model": "loaded"}
```

### `POST /api/predict`

`multipart/form-data`, одно поле — `file` (JPG/PNG/JPEG).

```bash
curl -X POST http://localhost:8000/api/predict \
     -F "file=@/path/to/xray.jpeg"
```

Ответ:

```json
{
  "prediction": "Pneumonia",
  "confidence": 97.3,
  "heatmap": "data:image/png;base64,iVBORw0KGgo..."
}
```

`heatmap` — это уже готовая картинка с наложенной тепловой картой
(оригинал 60% + Grad-CAM JET 40%), `<img src="...">` её сразу покажет.

## Как фронт это вызывает

`script.js` шлёт:

```js
const formData = new FormData();
formData.append("file", selectedFile);
fetch("http://localhost:8000/api/predict", { method: "POST", body: formData });
```

CORS открыт настежь (`CORS_ALLOW_ALL_ORIGINS = True` в `core/settings.py`) —
в проде это надо сузить до своего домена.

## Частые проблемы

- **`FileNotFoundError: .../PneumoniaClassification.pth`** — забыл положить
  `.pth` в `backend/model/`.
- **`size mismatch for fc1.0.weight`** при `load_state_dict` — архитектура
  `PneumoniaCNN` в `api/ml.py` разошлась с той, на которой обучали. Должна
  быть 1-в-1 с твоим train-скриптом.
- **CORS error в DevTools** — сервер не запущен, либо `corsheaders` не в
  `INSTALLED_APPS`.
- **`No module named 'cv2'`** — `pip install opencv-python` (на сервере без
  графики возьми `opencv-python-headless`).
