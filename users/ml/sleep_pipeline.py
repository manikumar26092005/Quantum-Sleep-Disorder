from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "sleep_health_lifestyle_poc.csv"
ARTIFACT_DIR = DATA_DIR / "sleep_qml_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["None", "Insomnia", "Sleep Apnea"]
QUANTUM_FEATURES = [
    "BMI Category",
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Quality of Sleep",
]

NUMERIC = [
    "Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
    "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP", "Diastolic_BP",
]
CATEGORICAL = ["Gender", "Occupation", "BMI Category"]


def ensure_dataset():
    if not DATASET_PATH.exists():
        from django.core.management import call_command
        call_command("generate_sleep_dataset")
    return DATASET_PATH


def load_raw() -> pd.DataFrame:
    ensure_dataset()
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)
    bp = df["Blood Pressure"].astype(str).str.split("/", expand=True)
    df["Systolic_BP"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
    return df


def preprocessing_artifact_path():
    return ARTIFACT_DIR / "preprocessing.joblib"


def metrics_path():
    return ARTIFACT_DIR / "metrics.json"


def classical_model_path():
    return ARTIFACT_DIR / "classical_svm.joblib"


def quantum_model_path():
    return ARTIFACT_DIR / "qsvc.dill"


def vqc_model_path():
    return ARTIFACT_DIR / "vqc.dill"


def run_preprocessing(force: bool = False) -> dict:
    if preprocessing_artifact_path().exists() and not force:
        artifact = joblib.load(preprocessing_artifact_path())
        return artifact["summary"]

    df = load_raw()
    # The paper describes 400 rows, while the explicit class counts sum to
    # 374. Treat the remaining 26 target-missing rows as unlabeled and do not
    # feed them to supervised training.
    labeled_df = df[df["Sleep Disorder"].isin(LABELS)].copy()
    feature_cols = NUMERIC + CATEGORICAL
    X = labeled_df[feature_cols].copy()
    y = labeled_df["Sleep Disorder"].astype(str)

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformer = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
    ])

    X_encoded = transformer.fit_transform(X)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_encoded, y_encoded)

    # Keep a second scaler specifically for the five quantum features.
    qdf = labeled_df[QUANTUM_FEATURES].copy()
    qdf["BMI Category"] = qdf["BMI Category"].map({
        "Normal": 0.20, "Normal Weight": 0.10, "Overweight": 0.65, "Obese": 0.90
    }).fillna(0.5)
    q_scaler = MinMaxScaler()
    Xq = q_scaler.fit_transform(qdf)
    Xq_balanced, yq_balanced = smote.fit_resample(Xq, y_encoded)

    # Reproducible quantum cap for the actual circuit training stage.
    rng = np.random.default_rng(42)
    quantum_indices = []
    for cls in range(len(LABELS)):
        cls_idx = np.where(yq_balanced == cls)[0]
        take = min(40, len(cls_idx))
        quantum_indices.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    quantum_indices = np.array(quantum_indices)

    Xq_train, Xq_test, yq_train, yq_test = train_test_split(
        Xq_balanced[quantum_indices], yq_balanced[quantum_indices],
        test_size=0.25, random_state=42, stratify=yq_balanced[quantum_indices]
    )

    # Classical baseline is trained on the full balanced set.
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_balanced, y_balanced, test_size=0.25, random_state=42, stratify=y_balanced
    )
    classical = SVC(kernel="rbf", C=2.0, probability=True, random_state=42)
    classical.fit(Xc_train, yc_train)
    yc_pred = classical.predict(Xc_test)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(Xc_train, yc_train)

    class_counts_before = df["Sleep Disorder"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict()
    class_counts_after = pd.Series(y_balanced).map(dict(enumerate(label_encoder.classes_))).value_counts().reindex(LABELS).fillna(0).astype(int).to_dict()

    summary = {
        "dataset_rows": int(len(df)),
        "labeled_rows": int(len(labeled_df)),
        "feature_count": 13,
        "predictor_count": 12,
        "target_classes": LABELS,
        "class_counts_before": class_counts_before,
        "class_counts_after_smote": class_counts_after,
        "quantum_feature_count": len(QUANTUM_FEATURES),
        "quantum_features": QUANTUM_FEATURES,
        "quantum_poc_samples": int(len(quantum_indices)),
        "classical_baseline_accuracy": float(accuracy_score(yc_test, yc_pred)),
        "classical_macro_f1": float(f1_score(yc_test, yc_pred, average="macro")),
        "classical_precision_macro": float(precision_score(yc_test, yc_pred, average="macro", zero_division=0)),
        "classical_recall_macro": float(recall_score(yc_test, yc_pred, average="macro", zero_division=0)),
        "classical_confusion_matrix": confusion_matrix(yc_test, yc_pred).tolist(),
        "paper_classical_accuracy": 0.7273,
        "paper_quantum_accuracy": 0.8100,
        "paper_quantum_advantage": 0.0827,
    }

    artifact = {
        "transformer": transformer,
        "label_encoder": label_encoder,
        "q_scaler": q_scaler,
        "classical_model": classical,
        "rf_model": rf,
        "quantum_features": QUANTUM_FEATURES,
        "summary": summary,
        "Xq_train": Xq_train,
        "Xq_test": Xq_test,
        "yq_train": yq_train,
        "yq_test": yq_test,
    }
    joblib.dump(artifact, preprocessing_artifact_path())
    joblib.dump(classical, classical_model_path())
    metrics_path().write_text(json.dumps(summary, indent=2))
    return summary


def get_artifact():
    if not preprocessing_artifact_path().exists():
        run_preprocessing()
    return joblib.load(preprocessing_artifact_path())


def quantum_feature_row(payload: dict, artifact: dict) -> np.ndarray:
    values = {
        "BMI Category": {"Normal": 0.20, "Normal Weight": 0.10, "Overweight": 0.65, "Obese": 0.90}.get(payload["bmi"], 0.5),
        "Age": float(payload["age"]),
        "Sleep Duration": float(payload["sleep_duration"]),
        "Physical Activity Level": float(payload["activity"]),
        "Quality of Sleep": float(payload["quality"]),
    }
    row = pd.DataFrame([values])[QUANTUM_FEATURES]
    return artifact["q_scaler"].transform(row)


def make_quantum_objects():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RealAmplitudes
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.algorithms import QSVC, VQC
    from qiskit_machine_learning.optimizers import COBYLA

    n = 5
    # Optimized Pauli-style angle encoding.
    fm = QuantumCircuit(n)
    from qiskit.circuit import ParameterVector
    x = ParameterVector("x", n)
    for i in range(n):
        fm.h(i)
        fm.ry(2 * np.pi * x[i], i)
    for i in range(n - 1):
        fm.cz(i, i + 1)
        fm.rz(np.pi * x[i] * x[i + 1], i + 1)

    sampler = StatevectorSampler(default_shots=256)
    fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(feature_map=fm, fidelity=fidelity, enforce_psd=True)
    qsvc = QSVC(quantum_kernel=kernel, C=2.0, probability=True)

    ansatz = RealAmplitudes(n, reps=1, entanglement="linear")
    vqc = VQC(
        feature_map=fm,
        ansatz=ansatz,
        sampler=sampler,
        optimizer=COBYLA(maxiter=15),
        loss="cross_entropy",
        interpret=lambda value: value % 3,
        output_shape=3,
    )
    return qsvc, vqc, fm


def train_quantum_models(force: bool = False) -> dict:
    if quantum_model_path().exists() and vqc_model_path().exists() and not force:
        artifact = get_artifact()
        return artifact["summary"] | {"quantum_status": "already_trained"}

    artifact = get_artifact()
    qsvc, vqc, fm = make_quantum_objects()
    X_train, X_test = artifact["Xq_train"], artifact["Xq_test"]
    y_train, y_test = artifact["yq_train"], artifact["yq_test"]

    qsvc.fit(X_train, y_train)
    q_pred = qsvc.predict(X_test)
    q_acc = float(accuracy_score(y_test, q_pred))
    q_f1 = float(f1_score(y_test, q_pred, average="macro"))

    vqc.fit(X_train, y_train)
    v_pred = vqc.predict(X_test)
    v_pred = np.asarray(v_pred).reshape(-1)
    v_acc = float(accuracy_score(y_test, v_pred))
    v_f1 = float(f1_score(y_test, v_pred, average="macro"))

    qsvc.to_dill(str(quantum_model_path()))
    vqc.to_dill(str(vqc_model_path()))

    metrics = {
        "quantum_status": "trained",
        "qsvc_accuracy": q_acc,
        "qsvc_macro_f1": q_f1,
        "vqc_accuracy": v_acc,
        "vqc_macro_f1": v_f1,
        "quantum_advantage_vs_poc_classical": q_acc - artifact["summary"]["classical_baseline_accuracy"],
        "paper_classical_accuracy": 0.7273,
        "paper_qsvc_accuracy": 0.8100,
        "paper_advantage": 0.0827,
        "quantum_training_samples": int(len(X_train)),
        "quantum_test_samples": int(len(X_test)),
        "quantum_features": QUANTUM_FEATURES,
        "feature_map": "5-qubit Pauli-style angle encoding + CZ entanglement",
    }
    merged = artifact["summary"] | metrics
    metrics_path().write_text(json.dumps(merged, indent=2))
    return merged


def load_quantum_models():
    if not quantum_model_path().exists() or not vqc_model_path().exists():
        raise FileNotFoundError("Quantum models are not trained yet. Open Quantum Model Training first.")
    from qiskit_machine_learning.algorithms import QSVC, VQC
    return QSVC.from_dill(str(quantum_model_path())), VQC.from_dill(str(vqc_model_path()))


def predict_quantum(payload: dict) -> dict:
    artifact = get_artifact()
    qsvc, vqc = load_quantum_models()
    x = quantum_feature_row(payload, artifact)
    q_pred = int(qsvc.predict(x)[0])
    v_pred = int(np.asarray(vqc.predict(x)).reshape(-1)[0])
    labels = artifact["label_encoder"]
    q_label = labels.inverse_transform([q_pred])[0]
    v_label = labels.inverse_transform([v_pred])[0]
    q_proba = qsvc.predict_proba(x)[0].tolist() if hasattr(qsvc, "predict_proba") else []
    return {
        "qsvc_prediction": q_label,
        "vqc_prediction": v_label,
        "qsvc_probabilities": {str(labels.inverse_transform([i])[0]): round(float(p) * 100, 2) for i, p in enumerate(q_proba)},
        "quantum_features": QUANTUM_FEATURES,
    }
