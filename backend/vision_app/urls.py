from django.urls import path
from . import views

urlpatterns = [
    path('scan/', views.ScanView.as_view()),
    path('scan/<int:pk>/', views.ScanView.as_view()),
    path('vision_models/', views.CVModelView.as_view())
]