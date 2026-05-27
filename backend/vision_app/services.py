import os 
import io
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from django.core.files.base import ContentFile
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from .models import ScanRecord, CVModel

LOADED_MODELS_CACHE = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_active_model(code_name):
    global LOADED_MODELS_CACHE

    try:
        db_model = CVModel.objects.get(code_name = code_name)
    except CVModel.DoesNotExist:
        return None
    
    if not db_model.is_active:
        if code_name in LOADED_MODELS_CACHE:
            del LOADED_MODELS_CACHE[code_name]
        return None
    
    if code_name not in LOADED_MODELS_CACHE:
        print(f"Loading model {code_name} to {DEVICE}...")

        model = torch.jit.load(db_model.model_file.path, map_location=DEVICE)
        model.eval()

        LOADED_MODELS_CACHE[code_name] = model

    return LOADED_MODELS_CACHE[code_name]


def get_last_conv2d_layer(model):
    last_conv = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv




# Working Func
# Classification CNN
def process_classification_task(scan_id, model_code_name):
    scan = ScanRecord.objects.get(id = scan_id)
    scan.status = 'in_progress'
    scan.save()

    model = get_active_model(model_code_name)
    db_model = CVModel.objects.get(code_name=model_code_name)

    if not model:
        scan.status = 'error'
        scan.prediction_label = 'Model Not Found or Deactivate'
        scan.save()
        return
    
    try:
        img_size = db_model.input_size

        image_path = scan.original_image.path
        img = Image.open(image_path).convert('RGB')

        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim= 0)
            confidence, predicted_class = torch.max(probabilities, 0)
        
        scan.prediction_label = f"Label {predicted_class.item()}"
        scan.confidence_score = round(confidence.item() * 100, 2)

        try:
            input_tensor.requires_grad = True
            target_layer = get_last_conv2d_layer(model)
            if target_layer:
                cam = GradCAM(model = model, target_layers = [target_layer])
                grayscale_cam = cam(input_tensor=input_tensor)[0,:]

                rgb_img = cv2.resize(np.array(img), (img_size, img_size))
                rgb_img = np.float32(rgb_img) / 255

                cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
                cam_pil = Image.fromarray((cam_image * 255).astype(np.uint8))
                
                buffer = io.BytesIO()
                cam_pil.save(buffer, format='JPEG', quality = 90)
                scan.gradcam_image.save(f"cam_{scan_id}.jpg", ContentFile(buffer.getvalue()), save = False)
            
            else:
                print("Convolutional layer not found, Grad-CAM failed")

        except Exception as cam_err:
            print("Error generation Grad-CAM: {cam_err}")

        scan.status = 'success'
        scan.save()
        print(f"Scanning {scan_id} completed successfully!")

    except Exception as e:
        scan.status = 'error'
        scan.prediction_label = f"Error process: {str(e)}"
        scan.save()
        print(f"ERROR: {e}")


# Detection CNN
def process_detection_task(scan_id, model_code_name):
    pass


# Segmentation CNN
def process_segmentation_task(scan_id, model_code_name):
    pass