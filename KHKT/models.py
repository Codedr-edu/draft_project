from django.db import models
from django.contrib.auth.models import User
# from django.db import models
from django.core.validators import FileExtensionValidator

# Create your models here.


class Models(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    title = models.CharField(max_length=200)
    description = models.TextField()
    base_model = models.CharField(max_length=100)
    epochs = models.IntegerField()
    learning_rate = models.FloatField()
    regularization = models.FloatField()
    batch_size = models.IntegerField()
    dataset = models.FileField(upload_to='train_data/', validators=[
        FileExtensionValidator(allowed_extensions=['zip', 'tar', 'gz'])])
    file = models.FileField(upload_to='models/')
    # uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=50, choices=[(
        'private', 'Private'), ('public', 'Public')], default='private')
    upvote = models.IntegerField(default=0)
    downvote = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.title


class Comment_Model(models.Model):
    model = models.ForeignKey(
        Models, on_delete=models.CASCADE, related_name='comments')
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    content = models.TextField()
    upvote = models.IntegerField(default=0)
    downvote = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f'Comment by {self.user.username} on {self.model.title}'
