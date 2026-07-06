import os
import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(filepath):
    """
    Loads the symptoms-disease CSV dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    return df

def split_features_target(df, target_col="Disease"):
    """
    Splits the dataframe into features (X) and target (y).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def get_symptom_features(X):
    """
    Returns the list of symptom feature names.
    """
    return list(X.columns)

def fit_label_encoder(y):
    """
    Fits and returns a LabelEncoder on the target labels.
    """
    le = LabelEncoder()
    le.fit(y)
    return le

def encode_target(y, le):
    """
    Encodes the target labels using a fitted LabelEncoder.
    """
    return le.transform(y)

def decode_target(y_encoded, le):
    """
    Decodes encoded labels back to original disease names.
    """
    return le.inverse_transform(y_encoded)

def create_input_vector(selected_symptoms, all_symptoms):
    """
    Creates a binary symptom vector (1 if present, 0 if absent)
    based on the selected symptoms and the reference list of all symptoms.
    
    Args:
        selected_symptoms (list): Symptoms selected by the user.
        all_symptoms (list): Complete list of symptoms used during training.
        
    Returns:
        list: A binary list of 0s and 1s corresponding to all_symptoms.
    """
    input_vector = [0] * len(all_symptoms)
    symptom_to_idx = {symptom: idx for idx, symptom in enumerate(all_symptoms)}
    
    for symptom in selected_symptoms:
        if symptom in symptom_to_idx:
            input_vector[symptom_to_idx[symptom]] = 1
            
    return input_vector
