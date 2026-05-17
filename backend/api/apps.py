from django.apps import AppConfig


class ApiConfig(AppConfig):
    name = "api"

    def ready(self):
        # Прогреваем модель при старте, чтобы первый запрос не висел
        # пока торч грузит веса.
        from . import ml
        try:
            ml.get_predictor()
        except FileNotFoundError:
            # Веса ещё не положили — это нормально, увидим понятную ошибку
            # уже на первом запросе.
            pass
