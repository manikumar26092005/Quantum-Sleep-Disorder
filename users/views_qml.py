from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.views.decorators.http import require_http_methods

from .ml.sleep_pipeline import (
    load_raw,
    get_artifact,
    run_preprocessing,
    train_quantum_models,
    predict_quantum,
)


def researcher_required(view_func):
    """Use the project's existing session login convention."""
    def wrapper(request, *args, **kwargs):
        if not request.session.get("loggeduser"):
            messages.error(request, "Please login as a researcher first.")
            return redirect("UserLogin")
        return view_func(request, *args, **kwargs)
    wrapper.__name__ = view_func.__name__
    return wrapper


@researcher_required
def SleepPreprocessing(request):
    df = load_raw()
    artifact = None
    if request.method == "POST":
        try:
            summary = run_preprocessing(force=True)
            messages.success(request, "Dataset preprocessing and SMOTE balancing completed.")
            return render(request, "users/SleepPreprocessing.html", {
                "summary": summary,
                "preview": df.head(10).to_dict("records"),
                "ran": True,
            })
        except Exception as exc:
            messages.error(request, f"Preprocessing failed: {exc}")
    else:
        try:
            artifact = get_artifact()
        except Exception:
            pass

    summary = artifact["summary"] if artifact else None
    return render(request, "users/SleepPreprocessing.html", {
        "summary": summary,
        "preview": df.head(10).to_dict("records"),
        "ran": bool(summary),
    })


@researcher_required
def QuantumModelTraining(request):
    result = None
    if request.method == "POST":
        try:
            result = train_quantum_models(force=True)
            messages.success(request, "QSVC and VQC training completed and models were saved.")
        except Exception as exc:
            messages.error(request, f"Quantum training failed: {exc}")
    else:
        try:
            result = get_artifact()["summary"]
            # Add metrics if they were saved previously.
            import json
            from .ml.sleep_pipeline import metrics_path
            if metrics_path().exists():
                result = json.loads(metrics_path().read_text())
        except Exception:
            pass
    return render(request, "users/QuantumModelTraining.html", {"result": result})


@researcher_required
@require_http_methods(["GET", "POST"])
def SleepPrediction(request):
    result = None
    if request.method == "POST":
        try:
            payload = {
                "bmi": request.POST.get("bmi", "Normal"),
                "age": request.POST.get("age", "35"),
                "sleep_duration": request.POST.get("sleep_duration", "7"),
                "activity": request.POST.get("activity", "60"),
                "quality": request.POST.get("quality", "7"),
            }
            result = predict_quantum(payload)
            result["input"] = payload
        except Exception as exc:
            messages.error(request, f"Prediction failed: {exc}")
    return render(request, "users/SleepPrediction.html", {"result": result})


@researcher_required
def SleepDatasetPreview(request):
    df = load_raw()
    return JsonResponse({
        "rows": len(df),
        "columns": list(df.columns),
        "class_counts": df["Sleep Disorder"].value_counts().to_dict(),
        "preview": df.head(20).to_dict("records"),
    })
