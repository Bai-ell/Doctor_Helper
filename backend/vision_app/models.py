from django.db import models
import uuid 
import os

def original_image_path(instance, filename):
    ext = filename.split('.')[-1]
    return os.path.join('scans/originals/', f"{uuid.uuid4()}.{ext}")

def gradcam_image_path(instance, filename):
    ext = filename.split('.')[-1]
    return os.path.join('scans/gradcam/', f"{uuid.uuid4()}.{ext}")


class CVModel(models.Model):
    TASK_CHOICES = (
        ('classification', 'Классификация (Grad-CAM)'),
        ('detection', 'Детекция (Bounding Boxes)'),
        ('segmentation', 'Сегментация (Маски объектов)'),
    )
    task_type = models.CharField(max_length=20, choices=TASK_CHOICES, default='classification', verbose_name='Тип задачи')
    input_size = models.IntegerField(default=224, verbose_name='Размер входа (px)')

    name = models.CharField(max_length = 255, verbose_name = 'Название модели')
    code_name = models.CharField(max_length = 100, verbose_name = 'Код модели по типу - pneumonia_v1')
    model_file = models.FileField(upload_to = 'cv_models', verbose_name = 'Файл весов модели')
    is_active = models.BooleanField(default = True, verbose_name = 'Активна')
    description = models.TextField(blank = True, verbose_name = 'Описание')

    def __str__(self):
        return f"{self.name} ({self.code_name}) - ({self.task_type})"


class ScanRecord(models.Model):
    STATUS_CHOICES = (
        ('pending', 'В обработке'),
        ('in progress', 'Процессе'),
        ('success', 'Успешно'),
        ('error', 'Ошибка'),
    )

    model_used = models.ForeignKey(CVModel, on_delete = models.SET_NULL, null = True, verbose_name = 'Использованная модель')

    original_image = models.ImageField(upload_to=original_image_path, verbose_name = 'Исходный снимок')
    gradcam_image = models.ImageField(upload_to = gradcam_image_path, null = True, verbose_name = 'Снимок с Grad-CAM')
    status = models.CharField(max_length = 20, choices = STATUS_CHOICES, default = 'pending')
    prediction_label = models.CharField(max_length=100, null = True, blank = True, verbose_name = 'Вердикт нейронки')
    confidence_score = models.FloatField(null = True, blank = True, verbose_name = 'Уверенность модели (%)')

    created_at = models.DateTimeField(auto_now_add = True)

    def __str__(self):
        return f"Scan {self.id}, - {self.status}"