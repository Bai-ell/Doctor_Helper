from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.http import Http404
from .models import CVModel, ScanRecord
from .serializers import CVModelSerializer, ScanSerializer
from rest_framework.permissions import AllowAny
from .tasks import run_classification_task

class CVModelView(APIView):
    permission_classes = [AllowAny] 

    def get(self, request):
        news = CVModel.objects.filter(is_active=True)
        serializer = CVModelSerializer(news, many=True)
        return Response(serializer.data)


class ScanView(APIView):

    def get(self, request, pk=None):
        if pk:
            try:
                scan = ScanRecord.objects.get(pk=pk)
                serializer = ScanSerializer(scan)
                return Response(serializer.data)
            except ScanRecord.DoesNotExist:
                raise Http404
        
        scans = ScanRecord.objects.all()
        serializer = ScanSerializer(scans, many=True)
        return Response(serializer.data)

    def post(self, request, pk=None):
        
        if pk:
            try:
                scan = ScanRecord.objects.get(pk=pk)
            except ScanRecord.DoesNotExist:
                raise Http404
            
            model_code_name = request.data.get('model_code_name')
            if not model_code_name and scan.model_used:
                model_code_name = scan.model_used.code_name
                
            if not model_code_name:
                return Response(
                    {"error": "Не указан код модели (model_code_name) для обработки"}, 
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            scan.status = 'pending'
            scan.prediction_label = 'Ожидает повторной обработки...'
            scan.confidence_score = 0.0
            scan.save()
            
            run_classification_task.delay(scan.id, model_code_name)
            
            serializer = ScanSerializer(scan)
            return Response(serializer.data, status=status.HTTP_200_OK)

        serializer = ScanSerializer(data=request.data)
        if serializer.is_valid():
            scan = serializer.save()
            
            if scan.model_used:
                model_code_name = scan.model_used.code_name
                run_classification_task.delay(scan.id, model_code_name)
            else:
                scan.status = 'error'
                scan.prediction_label = 'Ошибка: Модель ИИ не привязана к записи'
                scan.save()

            return Response(serializer.data, status=status.HTTP_201_CREATED)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)