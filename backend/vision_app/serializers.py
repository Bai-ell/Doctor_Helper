from .models import CVModel, ScanRecord
from rest_framework import serializers

class CVModelSerializer(serializers.ModelSerializer):
    class Meta:
        model = CVModel
        fields = ['id', 'task_type', 'input_size', 'name','code_name', 'model_file', 'is_active', 'description']


class ScanSerializer(serializers.ModelSerializer):

    class Meta:
        model = ScanRecord
        fields = ['model_used', 'original_image', 'gradcam_image', 'status', 'prediction_label', 'confidence_score', 'created_at'] 
