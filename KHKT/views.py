from django.shortcuts import render, redirect, get_object_or_404, get_list_or_404
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect
from django.template import loader
from .models import *
# from .hashed import hashed
from .check_kaggle_quota import check_kaggle_quota
from .kaggle_training import train_on_kaggle
from django.conf import settings
from django.views import generic
from django.urls import reverse
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.utils.decorators import method_decorator
from django.contrib.auth.mixins import LoginRequiredMixin, UserPassesTestMixin
from django.apps import AppConfig
import random
from django.db.models import Q
import datetime
import json
import hashlib
import os
import nbformat
from kaggle.api.kaggle_api_extended import KaggleApi
# Create your views here.


def index(request):
    latest_models = Models.objects.filter(
        status='public').order_by('-created_at')[:10]
    most_upvoted_models = Models.objects.filter(
        status='public').order_by('-upvote')[:10]
    context = {
        'latest_models': latest_models,
        'most_upvoted_models': most_upvoted_models,
    }
    return render(request, 'KHKT/index.html', context)


def login_view(request):
    if request.method == 'POST':
        username = request.POST['username']
        # email = request.POST['email']
        password = request.POST['password']
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('index')
        else:
            return render(request, 'KHKT/login.html', {'error': 'Invalid username or password'})
    return render(request, 'KHKT/login.html')


def logout_view(request):
    logout(request)
    return redirect('index')


def register(request):
    if request.method == 'POST':
        username = request.POST['username']
        email = request.POST['email']
        password = request.POST['password']
        if User.objects.filter(username=username).exists():
            return render(request, 'KHKT/register.html', {'error': 'Username already exists'})
        user = User.objects.create_user(
            username=username, email=email, password=password)
        login(request, user)
        return redirect('index')
    return render(request, 'KHKT/register.html')


@login_required
def create_model(request):
    if request.method == 'POST':
        title = request.POST['title']
        description = request.POST['description']
        base_model = request.POST['base_model']
        epochs = int(request.POST['epochs'])
        learning_rate = float(request.POST['learning_rate'])
        regularization = float(request.POST['regularization'])
        batch_size = int(request.POST['batch_size'])
        dataset = request.FILES['dataset']
        file = request.FILES['file']
        status = request.POST['status']

        model = Models.objects.create(
            user=request.user,
            title=title,
            description=description,
            base_model=base_model,
            epochs=epochs,
            learning_rate=learning_rate,
            regularization=regularization,
            batch_size=batch_size,
            dataset=dataset,
            file=file,
            status=status
        )
        return redirect('training_model', model_id=model.id)
    return render(request, 'KHKT/create_model.html')


@login_required
def training_model(request, model_id):
    model = get_object_or_404(Models, id=model_id, user=request.user)

    template_path = os.path.join(
        settings.BASE_DIR, "KHKT", "notebook", "notebook.ipynb")
    output_dir = os.path.join(
        settings.MEDIA_ROOT, "notebooks", str(request.user.id))
    os.makedirs(output_dir, exist_ok=True)

    nb = nbformat.read(template_path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = cell.source.replace("{{EPOCHS}}", str(model.epochs))
            cell.source = cell.source.replace(
                "{{LR}}", str(model.learning_rate))
            cell.source = cell.source.replace("{{MODEL}}", model.base_model)
            cell.source = cell.source.replace(
                "{{REGULARIZATION}}", str(model.regularization))
            cell.source = cell.source.replace(
                "{{BATCH_SIZE}}", str(model.batch_size))
            # cell.source = cell.source.replace(
        nbformat.write(nb, output_notebook)
    output_notebook = os.path.join(output_dir, "train.ipynb")

    # === 3. Kaggle API auth ===
    api = KaggleApi()
    api.authenticate()

    ok, remaining, used, limit = check_kaggle_quota(api, device="gpu")

    if not ok:
        return render(request, "KHKT/training_model.html", {
            "model": model,
            "error": f"Hết quota GPU trên Kaggle. Đã dùng {used}/{limit}h. Vui lòng thử lại sau."
        })
    else:
        train = train_on_kaggle(
            api=api,
            user_name=api.get_config_value("username"),
            model_slug=f"model-{model.id}-{model.title.replace(' ', '-')}",
            dataset_dir=os.path.join(settings.MEDIA_ROOT, model.dataset.name),
            notebook_dir=output_dir,
            use_gpu=True,
            timeout=7200
        )
        # model.status = 'public'
    return render(request, 'KHKT/training_model.html', {'model': model})


def model_detail(request, model_id):
    model = get_object_or_404(Models, id=model_id, status='public')
    comments = model.comments.all().order_by('-created_at')
    if request.method == 'POST':
        if not request.user.is_authenticated:
            return redirect('login')
        content = request.POST['content']
        Comment_Model.objects.create(
            model=model,
            user=request.user,
            content=content
        )
        return redirect('model_detail', model_id=model.id)
    return render(request, 'KHKT/model_detail.html', {'model': model, 'comments': comments})


def search_models(request):
    query = request.GET.get('q', '')
    results = Models.objects.filter(
        Q(title__icontains=query) | Q(description__icontains=query),
        status='public'
    ).order_by('-created_at')
    return render(request, 'KHKT/search_results.html', {'results': results, 'query': query})


@login_required
def upvote_model(request, model_id):
    model = get_object_or_404(Models, id=model_id, status='public')
    model.upvote += 1
    model.save()
    return redirect('model_detail', model_id=model.id)


@login_required
def downvote_model(request, model_id):
    model = get_object_or_404(Models, id=model_id, status='public')
    model.downvote += 1
    model.save()
    return redirect('model_detail', model_id=model.id)


@login_required
def upvote_comment(request, comment_id):
    comment = get_object_or_404(Comment_Model, id=comment_id)
    comment.upvote += 1
    comment.save()
    return redirect('model_detail', model_id=comment.model.id)


@login_required
def downvote_comment(request, comment_id):
    comment = get_object_or_404(Comment_Model, id=comment_id)
    comment.downvote += 1
    comment.save()
    return redirect('model_detail', model_id=comment.model.id)


def user_profile(request, username):
    user = get_object_or_404(User, username=username)
    models = Models.objects.filter(
        user=user, status='public').order_by('-created_at')
    return render(request, 'KHKT/user_profile.html', {'profile_user': user, 'models': models})


@login_required
def my_models(request):
    models = Models.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'KHKT/my_models.html', {'models': models})


@login_required
def delete_model(request, model_id):
    model = get_object_or_404(Models, id=model_id, user=request.user)
    if request.method == 'POST':
        model.delete()
        return redirect('my_models')
    return render(request, 'KHKT/delete_model.html', {'model': model})


@login_required
def delete_comment(request, comment_id):
    comment = get_object_or_404(
        Comment_Model, id=comment_id, user=request.user)
    if request.method == 'POST':
        model_id = comment.model.id
        comment.delete()
        return redirect('model_detail', model_id=model_id)
    return render(request, 'KHKT/delete_comment.html', {'comment': comment})


def about(request):
    return render(request, 'KHKT/about.html')


def list_models(request):
    models = Models.objects.filter(status='public').order_by('-created_at')
    return render(request, 'KHKT/list_models.html', {'models': models})
