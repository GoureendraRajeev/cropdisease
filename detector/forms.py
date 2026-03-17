from django import forms
from .models import DiseasePrediction

class PredictionForm(forms.ModelForm):
    class Meta:
        model = DiseasePrediction
        fields = ['image']
        widgets = {
            'image': forms.FileInput(attrs={'class': 'form-control', 'accept': 'image/*'})
        }
