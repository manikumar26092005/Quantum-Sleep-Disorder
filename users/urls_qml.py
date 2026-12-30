from django.urls import path
from . import views_qml

urlpatterns = [
    path("sleep-preprocessing/", views_qml.SleepPreprocessing, name="SleepPreprocessing"),
    path("quantum-model-training/", views_qml.QuantumModelTraining, name="QuantumModelTraining"),
    path("sleep-prediction/", views_qml.SleepPrediction, name="SleepPrediction"),
    path("sleep-dataset-preview/", views_qml.SleepDatasetPreview, name="SleepDatasetPreview"),
]
