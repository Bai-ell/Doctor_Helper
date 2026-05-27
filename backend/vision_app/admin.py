from django.contrib import admin
from .models import CVModel, ScanRecord

# Register your models here.
admin.site.register([CVModel, ScanRecord])