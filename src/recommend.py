import os
import pandas as pd

# Get the base project directory dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

class RecommendationEngine:
    def __init__(self):
        self.desc_df = None
        self.prec_df = None
        self.med_df = None
        self.diet_df = None
        self.work_df = None
        self.load_data()

    def load_data(self):
        """
        Loads all mapping datasets from CSV files.
        """
        try:
            self.desc_df = pd.read_csv(os.path.join(DATA_DIR, "description.csv"))
            self.prec_df = pd.read_csv(os.path.join(DATA_DIR, "precautions.csv"))
            self.med_df = pd.read_csv(os.path.join(DATA_DIR, "medications.csv"))
            self.diet_df = pd.read_csv(os.path.join(DATA_DIR, "diets.csv"))
            self.work_df = pd.read_csv(os.path.join(DATA_DIR, "workout.csv"))
        except Exception as e:
            print(f"Error loading recommendation datasets: {e}")

    def get_recommendations(self, disease):
        """
        Looks up description, precautions, medications, diets, and workouts for a disease.
        
        Args:
            disease (str): Name of the predicted disease.
            
        Returns:
            dict: Structured recommendation details.
        """
        result = {
            "disease": disease,
            "description": "No description available for this disease.",
            "precautions": [],
            "medications": [],
            "diets": [],
            "workouts": []
        }

        # 1. Look up Description
        if self.desc_df is not None:
            match = self.desc_df[self.desc_df["Disease"].str.lower() == disease.lower()]
            if not match.empty:
                result["description"] = match.iloc[0]["Description"]

        # 2. Look up Precautions
        if self.prec_df is not None:
            match = self.prec_df[self.prec_df["Disease"].str.lower() == disease.lower()]
            if not match.empty:
                row = match.iloc[0]
                prec_cols = ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]
                precautions = [row[col] for col in prec_cols if col in row and pd.notna(row[col]) and str(row[col]).strip() != ""]
                result["precautions"] = precautions

        # 3. Look up Medications
        if self.med_df is not None:
            match = self.med_df[self.med_df["Disease"].str.lower() == disease.lower()]
            if not match.empty:
                meds_str = match.iloc[0]["Medications"]
                if pd.notna(meds_str):
                    # Clean and split into list
                    result["medications"] = [m.strip() for m in meds_str.split(",") if m.strip()]

        # 4. Look up Diets
        if self.diet_df is not None:
            match = self.diet_df[self.diet_df["Disease"].str.lower() == disease.lower()]
            if not match.empty:
                diets_str = match.iloc[0]["Diets"]
                if pd.notna(diets_str):
                    result["diets"] = [d.strip() for d in diets_str.split(",") if d.strip()]

        # 5. Look up Workouts
        if self.work_df is not None:
            match = self.work_df[self.work_df["Disease"].str.lower() == disease.lower()]
            if not match.empty:
                work_str = match.iloc[0]["Workouts"]
                if pd.notna(work_str):
                    result["workouts"] = [w.strip() for w in work_str.split(",") if w.strip()]

        return result

# Global instance for easy importing
engine = RecommendationEngine()

def get_recommendations(disease):
    return engine.get_recommendations(disease)
