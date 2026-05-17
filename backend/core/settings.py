"""
Минимальные настройки Django для API пневмонии.
Для разработки — DEBUG=True, CORS открыт.
В продакшене обязательно поменять SECRET_KEY, DEBUG и CORS_ALLOWED_ORIGINS.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = "dev-secret-key-change-me-in-production"
DEBUG = True
ALLOWED_HOSTS = ["*"]

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.auth",
    "corsheaders",
    "api",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "core.urls"
WSGI_APPLICATION = "core.wsgi.application"

# CORS — фронт может стучаться с любого origin'а в dev-режиме
CORS_ALLOW_ALL_ORIGINS = True

# Файлы
DATA_UPLOAD_MAX_MEMORY_SIZE = 20 * 1024 * 1024   # 20 MB

# Где лежит .pth с весами модели
MODEL_PATH = BASE_DIR / "model" / "PneumoniaClassification.pth"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True

DATABASES = {}   # БД не нужна
