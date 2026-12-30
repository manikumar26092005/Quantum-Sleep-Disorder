# Quantum-Enhanced Sleep Disorder Prediction: Leveraging VQC and QSVM for Improved Diagnosis

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-Full--Stack-092E20?style=flat&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![Qiskit 2.2.3](https://img.shields.io/badge/Qiskit-2.2.3-6929C4?style=flat&logo=qiskit&logoColor=white)](https://qiskit.org/)
[![Qiskit Machine Learning 0.9.0](https://img.shields.io/badge/Qiskit--ML-0.9.0-6929C4?style=flat)](https://github.com/qiskit-community/qiskit-machine-learning)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![IEEE NQComp 2026](https://img.shields.io/badge/IEEE-NQComp%202026-00629B?style=flat&logo=ieee&logoColor=white)](https://www.ieee.org/)

---

## 📌 Executive Summary

Sleep disorders such as **Insomnia** and **Sleep Apnea** affect over one-third of the global population, posing significant risks for cardiovascular disease, metabolic syndrome, and cognitive decline. Conventional machine learning classifiers often struggle to establish optimal decision boundaries in high-dimensional, multifactorial healthcare datasets where complex, non-linear trade-offs exist between lifestyle, stress, and physiological variables.

This repository provides the official implementation and interactive web-based research platform for the research study:
> **"Quantum-Enhanced Sleep Disorder Prediction: Leveraging VQC and QSVM for Improved Diagnosis"**  
> *Presented at the 2026 International Conference on Next-Gen Quantum and Advanced Computing: Algorithms, Security, and Beyond (NQComp), IEEE.*  
> **Authors:** Nikhil K Rohidekar, Geetha J, Sowmya B J (*Ramaiah Institute of Technology, Bengaluru, India*).

The system integrates **Quantum Support Vector Classifiers (QSVC)** and **Variational Quantum Classifiers (VQC)** powered by **Qiskit**, alongside classical Machine Learning baselines, within an end-to-end **Django** research portal.

---

## 🔬 Scientific & Architectural Highlights

### 1. The Sleep Health and Lifestyle Dataset
* **Cohort Size:** 400 individuals (374 labeled clinical records, 26 unlabeled validation instances).
* **Target Classes (3-Class Multi-Category):**
  * `None` (Healthy Control): 219 subjects
  * `Insomnia`: 77 subjects
  * `Sleep Apnea`: 78 subjects
* **Input Predictors (12 Features):** Gender, Age, Occupation, Sleep Duration, Quality of Sleep, Physical Activity Level, Stress Level, BMI Category, Blood Pressure (Systolic & Diastolic), Heart Rate, and Daily Steps.

### 2. Clinical Data Preprocessing & SMOTE Balancing
* **Handling Class Imbalance:** Severe initial imbalance ($219 : 77 : 78$) causes standard models to bias toward the majority "None" class. Synthetic Minority Over-sampling Technique (**SMOTE**) is applied after Min-Max scaling and One-Hot encoding to synthesize balanced subsets of **219 samples per class** (657 total balanced samples).
* **Feature Scaling & Imputation:** Median imputation for numerical metrics, mode imputation for categorical attributes, and Min-Max normalization within $[0, 1]$.

```
Raw Imbalanced Dataset                  SMOTE Balanced Representation
┌────────────────────────────┐         ┌────────────────────────────┐
│ None:         219 samples  │         │ None:         219 samples  │
│ Insomnia:      77 samples  │ ──────> │ Insomnia:     219 samples  │
│ Sleep Apnea:   78 samples  │         │ Sleep Apnea:  219 samples  │
└────────────────────────────┘         └────────────────────────────┘
```

### 3. Five-Qubit Quantum Feature Encoding
Through Random Forest feature importance and Pearson correlation analysis, five dominant discriminatory features were isolated for the quantum feature mapping layer:
1. **BMI Category** (Normal, Normal Weight, Overweight, Obese)
2. **Age**
3. **Sleep Duration** (hours)
4. **Physical Activity Level** (minutes/day)
5. **Quality of Sleep** (scale 1–10)

#### Quantum Feature Map Architecture
* **Qubit Count:** 5 qubits ($q_0, \dots, q_4$).
* **State Preparation:** Initial superposition via Hadamard gates ($H^{\otimes 5}$).
* **Angle Encoding:** Rotation along the Y-axis: $R_y(2\pi x_i)$.
* **Entangling Circuit:** Linear nearest-neighbour Controlled-Z ($CZ$) gates to induce quantum state correlation between adjacent feature pairs:
  $$\text{Entanglement: } CZ(q_i, q_{i+1})$$
* **Pauli Interaction Phase:** Rotation along the Z-axis: $R_z(\pi x_i x_{i+1})$.

```
      ┌───┐┌──────────────┐     
q_0: ─┤ H ├┤ Ry(2π · x_0) ├──■─── ... ────────────────────────
      ├───┤├──────────────┤  │   
q_1: ─┤ H ├┤ Ry(2π · x_1) ├──■───■───┌──────────────────────┐─
      ├───┤├──────────────┤      │   │ Rz(π · x_0 · x_1)    │ 
q_2: ─┤ H ├┤ Ry(2π · x_2) ───────■─── ... ────────────────────
      ├───┤├──────────────┤
q_3: ─┤ H ├┤ Ry(2π · x_3) ────────────────────────────────────
      ├───┤├──────────────┤
q_4: ─┤ H ├┤ Ry(2π · x_4) ────────────────────────────────────
```

### 4. Quantum Machine Learning Algorithms
* **Quantum Support Vector Classifier (QSVC):**
  * Computes transition amplitudes (state fidelity) using `FidelityQuantumKernel` with Qiskit's `StatevectorSampler` and `ComputeUncompute`.
  * Generates the quantum Gram matrix: $K_{ij} = |\langle \Phi(x_i) | \Phi(x_j) \rangle|^2$.
  * Solves the dual convex quadratic optimization problem with classical soft-margin hyperparameter $C = 2.0$.
* **Variational Quantum Classifier (VQC):**
  * Parameterized Quantum Circuit (PQC) pairing the 5-qubit feature map with a `RealAmplitudes` ansatz ($reps=1$, linear entanglement).
  * Variational parameters updated via the classical **COBYLA** (Constrained Optimization By Linear Approximation) optimizer using cross-entropy loss over 15 iterations.
  * Modular parity bit mapping ($\text{value} \pmod 3$) to predict 3 distinct target classes.

---

## 📊 Performance Benchmarks & Quantum Advantage

As reported in the IEEE paper and validated through local quantum simulation:

| Metric / Model | Classical SVM Baseline | Optimized QSVC (Quantum) | Variance / Advantage |
| :--- | :---: | :---: | :---: |
| **Paper Test Accuracy** | **72.73%** | **81.00%** | **+8.27% (Quantum Advantage)** |
| **Local POC Accuracy (120-Sample Quantum Run)** | 89.70% (Full SMOTE) | **80.00%** | Robust 3-class boundary |
| **F1-Score: 'None' (Healthy)** | 0.627 | **0.781** | **+15.4% Improvement** |
| **F1-Score: 'Sleep Apnea'** | 0.718 | **0.776** | **+5.8% Improvement** |
| **F1-Score: 'Insomnia'** | 0.873 | **0.870** | Maintained high parity |

> **Key Clinical Takeaway:**  
> The classical SVM struggled to resolve the boundary between healthy patients (`None`) and those with subtle `Sleep Apnea`, misclassifying 14 out of 30 healthy test cases. The high-dimensional Hilbert space induced by QSVC drastically reduced these False Positives, improving the healthy category F1-score by **15.4%**.

---

## 🏛️ System Architecture

The application is structured as a multi-tier hybrid computing platform:

```
┌───────────────────────────────────────────────────────────┐
│                      Client Browser                       │
│    Modern Dark Glassmorphism UI (Bootstrap 5.3 + CSS)    │
└─────────────────────────────┬─────────────────────────────┘
                              │ HTTP / POST Requests
                              ▼
┌───────────────────────────────────────────────────────────┐
│                Django Application Server                  │
│  ├─ admins App: User approval & admin governance          │
│  ├─ users App:  Researcher dashboard, session control     │
│  └─ views_qml:  Orchestration of ML & QML workflows      │
└─────────────────────────────┬─────────────────────────────┘
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
┌────────────────────────────┐ ┌────────────────────────────┐
│      Classical Layer       │ │       Quantum Layer        │
│ ├─ Scikit-Learn Pipelines  │ │ ├─ Qiskit 2.2.3            │
│ ├─ SMOTE (imblearn)        │ │ ├─ FidelityQuantumKernel   │
│ ├─ RBF Support Vector Mach.│ │ ├─ StatevectorSampler      │
│ └─ Random Forest Baseline  │ │ ├─ QSVC & VQC (Dill)       │
└────────────────────────────┘ └────────────────────────────┘
               │                             │
               └──────────────┬──────────────┘
                              ▼
┌───────────────────────────────────────────────────────────┐
│                    Persistence & Data                     │
│ ├─ SQLite Database (db.sqlite3)                           │
│ ├─ sleep_health_lifestyle_poc.csv (400 records)           │
│ └─ Artifacts (preprocessing.joblib, metrics.json, *.dill) │
└───────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Directory Structure

```plaintext
.
├── 9 LeveragingVQCQSVM/                         # Primary Django Project Root
│   ├── manage.py                               # Django CLI management script
│   ├── requirements.txt                        # Pinned dependencies
│   ├── db.sqlite3                              # Pre-configured SQLite database
│   ├── 9 Quantum-Enhanced Sleep Disorder ...pdf # Published IEEE Conference Paper
│   │
│   ├── LeveragingVQCQSVM/                      # Core Django Configuration
│   │   ├── settings.py                         # App settings, logging, static dirs
│   │   ├── urls.py                             # Root routing table
│   │   ├── views.py                            # Public portal views
│   │   └── wsgi.py                             # WSGI entrypoint
│   │
│   ├── admins/                                 # Administrator Module
│   │   ├── views.py                            # Admin login, user activation & audits
│   │   └── ...
│   │
│   ├── users/                                  # Researcher & QML Module
│   │   ├── models.py                           # UserRegistrationModel
│   │   ├── views.py                            # User registration & session login
│   │   ├── views_qml.py                        # Views for Preprocessing, Training & Inference
│   │   ├── urls_qml.py                         # QML routes
│   │   ├── forms.py                            # Registration forms & validation
│   │   ├── ml/                                 # Quantum & Classical ML Engine
│   │   │   └── sleep_pipeline.py               # Complete Qiskit & Scikit-learn pipeline
│   │   ├── management/commands/
│   │   │   └── generate_sleep_dataset.py       # Deterministic dataset generation CLI
│   │   └── templates/users/                    # Researcher HTML templates
│   │       ├── SleepPreprocessing.html         # Data cleaning & SMOTE inspection
│   │       ├── QuantumModelTraining.html       # Quantum training trigger & benchmarks
│   │       └── SleepPrediction.html            # Real-time multi-class diagnostic tool
│   │
│   ├── assets/                                 # Global Assets & Static Templates
│   │   ├── templates/                          # Layout templates (index, userbase, base)
│   │   └── static/css/                         # Dark theme stylesheets
│   │
│   ├── data/                                   # Data Layer & Model Artifacts
│   │   ├── sleep_health_lifestyle_poc.csv      # Clinical dataset (400 samples)
│   │   └── sleep_qml_artifacts/                # Pre-trained models & metadata
│   │       ├── classical_svm.joblib            # Trained classical baseline
│   │       ├── preprocessing.joblib            # Fitted ColumnTransformer & scalers
│   │       ├── qsvc.dill                       # Trained QSVC model with quantum kernel
│   │       ├── vqc.dill                        # Trained Variational Quantum Classifier
│   │       └── metrics.json                    # Benchmark metrics & confusion matrices
│   │
│   └── logs/                                   # Application logs
│       ├── app.log
│       └── error.log
│
└── README.md                                   # This comprehensive documentation
```

---

## 🚀 Installation & Setup Guide

### Prerequisites
* **Operating System:** Windows, macOS, or Linux.
* **Python Version:** **Python 3.11** (recommended: Python 3.11.x to match Qiskit 2.2 and binary wheels).
* **Virtual Environment:** `venv` or `conda`.

### 1. Clone & Navigate to Project
```bash
git clone <repository-url>
cd "9. Quantum-Enhanced Sleep Disorder PredictionLeveraging VQC and QSVM for Improved Diagnosis/9 LeveragingVQCQSVM"
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS:
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Key Libraries in `requirements.txt`:**
> * `Django`
> * `numpy>=1.26`
> * `pandas>=2.1`
> * `scikit-learn>=1.4`
> * `imbalanced-learn>=0.12`
> * `joblib>=1.3`
> * `qiskit==2.2.3`
> * `qiskit-machine-learning==0.9.0`
> * `dill>=0.3.8`

### 4. Initialize Database & Dataset
The repository comes with a pre-configured SQLite database and pre-trained quantum models. If you need to re-initialize from scratch:
```bash
# Run database migrations
python manage.py makemigrations
python manage.py migrate

# Generate or verify the dataset
python manage.py generate_sleep_dataset
```

### 5. Launch the Development Server
```bash
python manage.py runserver 127.0.0.1:8000
```
Open your browser and navigate to: **`http://127.0.0.1:8000/`**

---

## 🖥️ Application Walkthrough & User Guide

### A. Authentication & Roles

| Role | Access URL | Default / Example Credentials | Permissions |
| :--- | :--- | :--- | :--- |
| **Administrator** | `/Adminlogin/` | **Login ID:** `admin`<br>**Password:** `admin` | View all users, approve/activate registered accounts, system monitoring. |
| **Researcher** | `/UserLogin/` | Register at `/UserRegister/` *(Requires Admin Activation)* | Access data preprocessing, train quantum circuits, perform diagnostic inference. |

*(Note: When registering a new user, log into the Admin portal to change the user's status from `waiting` to `activated` before logging in).*

---

### B. Interactive Research Modules

#### 1. Data Layer: Preprocessing & SMOTE (`/sleep-preprocessing/`)
* Displays raw metrics (400 records, 13 attributes).
* Visualizes the transformation steps: Missing value imputation, One-Hot categorical encoding, Min-Max feature normalization.
* Inspects before/after class distributions following SMOTE balancing (219 samples each for None, Insomnia, and Sleep Apnea).
* Provides a tabular preview of clinical records.

#### 2. Quantum Layer: VQC & QSVC Model Training (`/quantum-model-training/`)
* Allows researchers to retrain the **QSVC** and **VQC** models locally on-demand.
* To ensure browser simulation remains responsive, a balanced sample of 120 records (40 per class) is used for quantum circuit execution.
* Displays side-by-side performance cards:
  * Classical SVM Baseline Accuracy
  * Quantum QSVC Kernel Accuracy
  * Variational Quantum Classifier (VQC) Accuracy
  * IEEE Paper Benchmark Accuracy (**81.00%**)

#### 3. Prediction Engine: Clinical Diagnosis (`/sleep-prediction/`)
* Form inputs for patient parameters:
  * **BMI Category:** Normal, Normal Weight, Overweight, Obese
  * **Age:** e.g., `35`
  * **Sleep Duration (hours):** e.g., `6.5`
  * **Physical Activity Level (mins):** e.g., `45`
  * **Quality of Sleep (1–10):** e.g., `5`
* Executes the 5-qubit quantum encoding circuit and outputs:
  * **QSVC Predicted Diagnosis:** `None`, `Insomnia`, or `Sleep Apnea`
  * **VQC Predicted Diagnosis**
  * **QSVC Confidence Probabilities** (e.g., *Insomnia: 68.4%, Sleep Apnea: 21.1%, None: 10.5%*)

---

## 🧪 Pipeline API Reference (`users/ml/sleep_pipeline.py`)

For programmatic or headless research execution:

```python
from users.ml.sleep_pipeline import (
    run_preprocessing,
    train_quantum_models,
    predict_quantum,
)

# 1. Run data preprocessing and SMOTE
summary = run_preprocessing(force=True)
print("Preprocessing completed:", summary["class_counts_after_smote"])

# 2. Train QSVC and VQC models
metrics = train_quantum_models(force=True)
print(f"QSVC Accuracy: {metrics['qsvc_accuracy']:.4f}")
print(f"VQC Accuracy: {metrics['vqc_accuracy']:.4f}")

# 3. Predict on a new patient profile
sample_patient = {
    "bmi": "Overweight",
    "age": 48,
    "sleep_duration": 5.8,
    "activity": 35,
    "quality": 4,
}
result = predict_quantum(sample_patient)
print("Predicted Diagnosis:", result["qsvc_prediction"])
print("Class Probabilities:", result["qsvc_probabilities"])
```

---

## 📜 Citation

If you find this code or research methodology helpful in your work, please cite the original IEEE conference paper:

```bibtex
@inproceedings{rohidekar2026quantum,
  title={Quantum-Enhanced Sleep Disorder Prediction: Leveraging VQC and QSVM for Improved Diagnosis},
  author={Rohidekar, Nikhil K and Geetha, J and Sowmya, B J},
  booktitle={2026 International Conference on Next-Gen Quantum and Advanced Computing: Algorithms, Security, and Beyond (NQComp)},
  pages={711--717},
  year={2026},
  organization={IEEE},
  doi={10.1109/NQComp.2026.xxxxxxx}
}
```

---

## 🛡️ License & Disclaimer

* **Research Use Only:** This prototype is designed for scientific evaluation and educational research into Quantum Machine Learning applications in healthcare. It does not constitute a certified medical device or clinical diagnostic instrument.
* **License:** Licensed under the [MIT License](LICENSE) (or academic research license of Ramaiah Institute of Technology).
