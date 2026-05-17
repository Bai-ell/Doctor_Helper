"""
HTTP endpoints для анализа рентгеновских снимков.
"""
import logging

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST
from PIL import Image, UnidentifiedImageError

from . import ml

logger = logging.getLogger(__name__)


@require_GET
def health(request):
    """GET /api/health — проверка что бэк жив и модель подгрузилась."""
    try:
        ml.get_predictor()
        return JsonResponse({"status": "ok", "model": "loaded"})
    except FileNotFoundError as e:
        return JsonResponse({"status": "error", "detail": str(e)}, status=503)


@csrf_exempt
@require_POST
def predict(request):
    """
    POST /api/predict
    multipart/form-data, поле "file" — изображение JPG/PNG.

    Ответ:
    {
      "prediction": "Pneumonia" | "Normal",
      "confidence": 97.3,
      "heatmap": "data:image/png;base64,..."
    }
    """
    uploaded = request.FILES.get("file")
    if uploaded is None:
        return JsonResponse(
            {"error": "Файл не загружен. Поле должно называться 'file'."},
            status=400,
        )

    # Открываем картинку
    try:
        pil_image = Image.open(uploaded)
        pil_image.load()  # вычитываем целиком, чтобы поймать битые файлы сразу
    except UnidentifiedImageError:
        return JsonResponse(
            {"error": "Файл не похож на изображение"}, status=400
        )
    except Exception as e:
        return JsonResponse(
            {"error": f"Ошибка чтения файла: {e}"}, status=400
        )

    # Прогоняем через модель
    try:
        predictor = ml.get_predictor()
        result = predictor.predict(pil_image)
    except FileNotFoundError as e:
        return JsonResponse({"error": str(e)}, status=503)
    except Exception as e:
        logger.exception("Ошибка инференса")
        return JsonResponse(
            {"error": f"Ошибка инференса: {e}"}, status=500
        )

    return JsonResponse(result)
