from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.models import User
from django.contrib import messages
from .models import DiseasePrediction
from .forms import PredictionForm
from .ml_utils import predict_image

def home(request):
    return render(request, 'home.html')

def register_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password1')
        
        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {
                'form': {'errors': {'username': ['This username is already taken.']}}
            })
            
        user = User.objects.create_user(username=username, email=email, password=password)
        login(request, user)
        return redirect('dashboard')
        
    return render(request, 'register.html')

def login_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('dashboard')
            
        messages.error(request, 'Invalid username or password.')
        return redirect('login')
        
    return render(request, 'login.html')

def logout_view(request):
    logout(request)
    return redirect('home')

@login_required
def dashboard(request):
    predictions = DiseasePrediction.objects.filter(user=request.user).order_by('-created_at')
    context = {
        'predictions': predictions
    }
    return render(request, 'dashboard.html', context)

@login_required
def upload_view(request):
    if request.method == 'POST':
        form = PredictionForm(request.POST, request.FILES)
        if form.is_valid():
            prediction_obj = form.save(commit=False)
            prediction_obj.user = request.user
            prediction_obj.save() # Save to get the image path
            
            # Predict
            disease_name, confidence, recommendation = predict_image(prediction_obj.image.path)
            
            # Update object
            prediction_obj.disease_name = disease_name
            prediction_obj.confidence = confidence
            prediction_obj.recommendation = recommendation
            prediction_obj.save()
            
            return redirect('result', pk=prediction_obj.pk)
    else:
        form = PredictionForm()
        
    return render(request, 'upload.html', {'form': form})

@login_required
def result_view(request, pk):
    prediction = get_object_or_404(DiseasePrediction, pk=pk, user=request.user)
    # The UI uses prediction.treatment in 'result.html', wait, let's map recommendation correctly.
    prediction.treatment = prediction.recommendation
    return render(request, 'result.html', {'prediction': prediction})