from django.db import models
from django.contrib.auth.models import User

# Create your models here.

class DiseasePrediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    image = models.ImageField(upload_to='disease_images/', help_text="Upload leaf image for disease detection")
    disease_name = models.CharField(max_length=255, blank=True, null=True)
    confidence = models.FloatField(blank=True, null=True)
    recommendation = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.disease_name or 'Unknown'} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"
