# AuraMed: Personalized Healthcare & Medicine Recommendation System

AuraMed is an end-to-end Machine Learning and Streamlit web application designed to analyze patient symptoms, predict potential medical conditions, and generate personalized lifestyle, dietary, physical, and pharmaceutical recommendations. 

The core predictive engine is trained on a synthetic clinical dataset featuring **40 distinct diseases** and **152 clinical symptoms**, comparing multiple classifier architectures to deploy the highest-performing model.

---

## 🚀 Key Features

* **AI Diagnostic Classifier:** Evaluates an input vector of binary symptoms and outputs the primary diagnostic prediction along with model confidence.
* **Differential Diagnostics:** Displays a visual breakdown of the top-3 alternative (differential) diagnoses and their associated matching percentages.
* **Personalized Recommendations:** Exposes detailed clinical guides across five tabs:
  1. **📖 Clinical Description** — Detailed explanation of the condition.
  2. **💊 Medications Plan** — Standard pharmaceutical regimens (for display only).
  3. **🛡️ Safety Precautions** — Preventative measures and lifestyle instructions.
  4. **🥗 Diet & Nutrition** — Curated meal and nutritional guidelines.
  5. **💪 Recommended Workouts** — Suggested physical activities and exercise guidelines.
* **Session Diagnostic Log:** Persists a table of query history in the current session (vitals, reported symptoms, predicted condition, and confidence).
* **Clinical Glassmorphic UI:** A dark, high-fidelity user interface built with custom styling, micro-animations, and responsive layouts.

---

## 📁 Project Structure

```text
/data
  ├── disease_symptoms.csv  → 4,000 synthetic patient-symptom rows
  ├── description.csv       → Descriptions for all 40 diseases
  ├── precautions.csv       → Prevention checklists for all 40 diseases
  ├── medications.csv       → Pharmaceutical drugs mapping
  ├── diets.csv             → Dietary recommendations mapping
  └── workout.csv           → Workout guidelines mapping
/models
  ├── model.pkl             → Serialized winner model (Logistic Regression)
  ├── label_encoder.pkl     → Serialized target LabelEncoder
  └── symptom_features.json → JSON list of symptom keys
/reports
  ├── metrics.json          → Model evaluation report (Accuracy, Precision, Recall, F1)
  └── confusion_matrix.png  → Confusion matrix visualization on test set
/src
  ├── preprocessing.py      → Feature splitting, label encoding, and vector formatting
  ├── train_model.py        → Model comparison, Stratified K-Fold CV, and serialization
  └── recommend.py          → Recommendation lookup queries
/scripts
  └── generate_data.py      → Synthetic dataset builder
/app.py                     → Streamlit frontend web application
/requirements.txt           → Python package dependencies
/.gitignore                 → Files to ignore in Git
/README.md                  → Project documentation (this file)
```

---

## 🛠️ Local Installation & Setup

Follow these steps to run AuraMed on your local machine:

### 1. Clone or Open the Directory
Open your terminal and navigate to the project directory:
```bash
cd Disease-Prediction-and-Medical-Recommendation-System-main
```

### 2. Create and Activate a Virtual Environment
Create a clean environment to manage dependencies:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required packages:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset & Model Training Pipeline

AuraMed comes preloaded with generated datasets and a trained winner model, so you can run the Streamlit app immediately. However, you can regenerate data or retrain models at any time.

### 1. (Optional) Regenerate Datasets
If you want to regenerate the synthetic datasets:
```bash
python scripts/generate_data.py
```
This script creates `disease_symptoms.csv` with 4,000 cases (100 per disease) by setting high probabilities for primary symptoms, moderate probabilities for secondary symptoms, and low probabilities for random noise symptoms.

### 2. (Optional) Retrain and Compare Models
To train the machine learning models:
```bash
python src/train_model.py
```
This script runs a **5-fold Stratified Cross-Validation** comparison across:
* Logistic Regression
* Random Forest Classifier
* Support Vector Classifier (SVM)
* Gradient Boosting Classifier
* XGBoost Classifier

It evaluates the winning model on an independent test set (20% split) and saves performance reports.
* **Winner Model:** **Logistic Regression** (CV F1-weighted: **97.18%**)
* **Test Set Performance:** F1-Score: **95.87%** | Accuracy: **95.87%**

---

## 🖥️ Running the Web App

Start the Streamlit development server locally:
```bash
streamlit run app.py
```
The app will automatically launch in your default web browser at `http://localhost:8501`.

---

## ☁️ Streamlit Community Cloud Deployment

To deploy AuraMed to **Streamlit Community Cloud**:

1. **Commit Code to GitHub:**
   Push your repository to GitHub. Make sure it contains:
   * `app.py`
   * `/src/`
   * `/models/` (the serialized `model.pkl`, `label_encoder.pkl`, and `symptom_features.json` must be included so the cloud server can run without retraining)
   * `/data/`
   * `requirements.txt`
2. **Sign In to Streamlit Cloud:**
   Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. **Deploy New App:**
   * Click **"New app"**
   * Select your Repository, Branch (`main`), and Main file path (`app.py`)
   * Click **"Deploy!"**
4. Streamlit will install dependencies from `requirements.txt` and launch the app online!

---

## ⚠️ Medical Disclaimer
AuraMed is a machine learning prototype developed strictly for demonstration and educational purposes. The underlying data is synthetically generated and does not represent audited clinical trials or real medical research. 

This tool is **not** a diagnostic device, does **not** provide professional medical advice, and is **not** a substitute for clinical diagnosis or treatment by a licensed physician. If you are experiencing real symptoms, consult a qualified healthcare provider immediately.
