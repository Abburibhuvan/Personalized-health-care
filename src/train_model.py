import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Import models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# Attempt to import XGBoost, with a fallback warning if not installed
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("Warning: XGBoost is not installed. Skipping XGBoost in model comparison.")

from preprocessing import load_data, split_features_target, fit_label_encoder, encode_target

def train_and_compare():
    # Make directories for outputs
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Load and preprocess data
    data_path = os.path.join("data", "disease_symptoms.csv")
    print(f"Loading data from {data_path}...")
    df = load_data(data_path)
    
    X, y = split_features_target(df)
    symptoms = list(X.columns)
    
    # Save the symptom features list as JSON
    symptoms_path = os.path.join("models", "symptom_features.json")
    with open(symptoms_path, "w") as f:
        json.dump(symptoms, f, indent=4)
    print(f"Saved symptom features list to {symptoms_path}")

    # Encode labels
    le = fit_label_encoder(y)
    y_encoded = encode_target(y, le)
    
    # Save label encoder
    le_path = os.path.join("models", "label_encoder.pkl")
    joblib.dump(le, le_path)
    print(f"Saved LabelEncoder to {le_path}")

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(eval_metric="mlogloss", random_state=42)

    # Compare models using Stratified K-Fold CV F1-weighted score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_score = -1.0
    best_model_name = None
    best_model = None
    
    print("\n--- Model Comparison (5-Fold Cross-Validation) ---")
    for name, model in models.items():
        # Using f1_weighted to handle multi-class class representation
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=-1)
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        print(f"{name}: CV F1-weighted = {mean_score:.4f} (+/- {std_score:.4f})")
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = model

    print(f"\nWinner: {best_model_name} with CV F1-weighted = {best_score:.4f}")

    # Train best model on full training set
    print(f"Training final {best_model_name} model on train set...")
    best_model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    
    print("\n--- Evaluation on Test Set ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # Save metrics to reports
    metrics = {
        "best_model_name": best_model_name,
        "test_accuracy": acc,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1_score": f1
    }
    metrics_path = os.path.join("reports", "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved evaluation metrics to {metrics_path}")

    # Generate and save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, 
        annot=False, 
        cmap="Blues", 
        xticklabels=le.classes_, 
        yticklabels=le.classes_
    )
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.ylabel("Actual Disease")
    plt.xlabel("Predicted Disease")
    plt.tight_layout()
    
    cm_path = os.path.join("reports", "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

    # Save final model
    model_path = os.path.join("models", "model.pkl")
    joblib.dump(best_model, model_path)
    print(f"Saved trained model to {model_path}")

if __name__ == "__main__":
    train_and_compare()
