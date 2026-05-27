from celery import shared_task
from .services import process_classification_task, process_detection_task, process_segmentation_task

@shared_task
def run_classification_task(scan_id, model_code_name):
    process_classification_task(scan_id, model_code_name)

@shared_task
def run_detection_task(scan_id, model_code_name):
    process_detection_task(scan_id, model_code_name)

@shared_task
def run_segmentation_task(scan_id, model_code_name):
    process_segmentation_task(scan_id, model_code_name)