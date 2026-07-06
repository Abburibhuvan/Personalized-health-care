import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Add the src/ directory to the python path to resolve imports safely
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import create_input_vector
from recommend import get_recommendations

# Set page configuration with a modern theme and layout
st.set_page_config(
    page_title="AuraMed | Personalized Healthcare System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Custom Styling & Theme -----------------
# Premium clinical theme styling using modern fonts, gradients, glassmorphism, and responsive layouts
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Apply custom font globally */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container background */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d1527 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Custom headers */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    /* Gradient banner title */
    .gradient-text {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    /* Subtitle */
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphic recommendation cards */
    .rec-card {
        background: rgba(13, 25, 47, 0.6);
        border: 1px solid rgba(0, 242, 254, 0.15);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .rec-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 242, 254, 0.35);
    }
    
    .card-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 15px;
        color: #00f2fe;
    }
    
    /* Item list chips */
    .chip {
        display: inline-block;
        background: rgba(79, 172, 254, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 20px;
        padding: 6px 14px;
        margin: 4px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Precaution checklist items */
    .precaution-item {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 10px;
        color: #cbd5e1;
    }
    
    .precaution-icon {
        color: #10b981;
        font-weight: bold;
    }
    
    /* Prediction Banner */
    .prediction-banner {
        background: linear-gradient(135deg, rgba(13, 25, 47, 0.8) 0%, rgba(20, 35, 70, 0.8) 100%);
        border: 2px solid #00f2fe;
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 10px 40px 0 rgba(0, 242, 254, 0.1);
    }
    
    .prediction-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 5px;
    }
    
    .prediction-label {
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 0.85rem;
    }
    
    .confidence-badge {
        display: inline-block;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 6px 18px;
        border-radius: 30px;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 15px;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    
    /* Alternative predictions progress bar styling */
    .alt-container {
        background: rgba(13, 25, 47, 0.4);
        padding: 20px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .alt-row {
        margin-bottom: 15px;
    }
    
    .alt-row:last-child {
        margin-bottom: 0;
    }
    
    .alt-info {
        display: flex;
        justify-content: space-between;
        margin-bottom: 6px;
        font-weight: 500;
        font-size: 0.95rem;
    }
    
    .alt-bar-bg {
        background: rgba(255, 255, 255, 0.07);
        border-radius: 8px;
        height: 10px;
        width: 100%;
        overflow: hidden;
    }
    
    .alt-bar-fill {
        background: linear-gradient(90deg, #3b82f6, #00f2fe);
        height: 100%;
        border-radius: 8px;
    }
    
    /* Custom Sidebar Warning Panel */
    .sidebar-warning {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.25);
        padding: 16px;
        border-radius: 12px;
        color: #fca5a5;
        font-size: 0.85rem;
        margin-top: 20px;
        line-height: 1.4;
    }
    
    /* Custom Footer styling */
    .footer {
        text-align: center;
        padding: 24px 0;
        margin-top: 40px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        color: #64748b;
        font-size: 0.85rem;
    }
    
    /* Styled Submit Button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%) !important;
        color: #0b0f19 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 30px !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        transition: transform 0.1s ease, box-shadow 0.2s ease !important;
        width: 100%;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.4) !important;
        color: #0b0f19 !important;
    }
    
    div.stButton > button:first-child:active {
        transform: translateY(1px);
    }
</style>
""", unsafe_allow_html=True)


# ----------------- Resource Loading -----------------
# Cache the models and list of symptoms at startup for instantaneous loading times
@st.cache_resource
def load_model_artifacts():
    """
    Loads and caches the model, label encoder, and symptom list.
    """
    # Relative path calculation
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "model.pkl")
    le_path = os.path.join(base_dir, "models", "label_encoder.pkl")
    symptoms_path = os.path.join(base_dir, "models", "symptom_features.json")
    
    # Check if files exist
    if not (os.path.exists(model_path) and os.path.exists(le_path) and os.path.exists(symptoms_path)):
        st.error("Error: Trained model artifacts not found! Please run the training script: `python src/train_model.py` first.")
        st.stop()
        
    model = joblib.load(model_path)
    le = joblib.load(le_path)
    with open(symptoms_path, "r") as f:
        symptoms = json.load(f)
        
    return model, le, symptoms

# Load artifacts
try:
    model, le, all_symptoms = load_model_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()


# ----------------- Sidebar Content -----------------
st.sidebar.markdown("<div style='text-align: center; margin-bottom: 20px;'><h2 style='margin-bottom: 0px;'>🩺 AuraMed</h2><span style='color: #64748b; font-size: 0.9rem;'>Personalized Clinical Assistant</span></div>", unsafe_allow_html=True)
st.sidebar.write("AuraMed is an AI-powered clinical decision support tool designed to analyze patient symptoms, predict potential diagnoses, and recommend tailored care pathways, lifestyle habits, and nutritional recommendations.")

st.sidebar.subheader("App Metrics")
st.sidebar.markdown(f"🟢 **Core Model:** Logistic Regression<br>🧪 **Registered Symptoms:** {len(all_symptoms)}<br>🏥 **Covered Diseases:** {len(le.classes_)}", unsafe_allow_html=True)

# Interactive session history control
st.sidebar.markdown("---")
st.sidebar.subheader("History Controls")
clear_history = st.sidebar.button("Clear Search History")

# Mandatory Medical Disclaimer
st.sidebar.markdown(
    """
    <div class="sidebar-warning">
        <strong>⚠️ IMPORTANT MEDICAL DISCLAIMER:</strong><br>
        This application utilizes synthetic healthcare data and machine learning for demonstration purposes. It does NOT constitute medical diagnosis, advice, or treatment. 
        Always seek the guidance of a qualified medical professional for health concerns.
    </div>
    """,
    unsafe_allow_html=True
)


# ----------------- Initialization -----------------
# Set up session history
if 'history' not in st.session_state or clear_history:
    st.session_state['history'] = []


# ----------------- Main Layout -----------------
st.markdown("<div class='gradient-text'>AuraMed Clinical Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Select symptoms below to generate an AI-driven clinical prediction and custom healthcare recommendations.</div>", unsafe_allow_html=True)

# Symptom Formatting Map for Display
symptom_display_map = {s: s.replace("_", " ").title() for s in all_symptoms}
display_to_symptom_map = {v: k for k, v in symptom_display_map.items()}
sorted_display_options = sorted(list(symptom_display_map.values()))

# Query Entry Form
st.markdown("### 🔍 Enter Patient Profile & Symptoms")
col_input, col_info = st.columns([2, 1], gap="large")

with col_input:
    selected_symptoms_display = st.multiselect(
        "Reported Symptoms:",
        options=sorted_display_options,
        placeholder="Search and select symptoms (e.g. Fever, Cough, Chills)...",
        help="Type to search and select one or more symptoms."
    )
    
    # Optional vitals inputs for context (clinical realism)
    col_v1, col_v2, col_v3 = st.columns(3)
    with col_v1:
        temp = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=43.0, value=37.0, step=0.1)
    with col_v2:
        bp_sys = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=200, value=120)
    with col_v3:
        bp_dia = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=120, value=80)

    predict_btn = st.button("Generate Diagnostic Report")

with col_info:
    st.markdown(
        """
        <div style="background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.05); padding: 20px; border-radius: 16px;">
            <h4 style="margin-top: 0px; color: #38bdf8;">💡 User Instructions</h4>
            <ul style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 0px; padding-left: 20px;">
                <li>Start typing in the symptom box to quickly filter symptoms.</li>
                <li>You must select <strong>at least 1 symptom</strong> to trigger a prediction.</li>
                <li>Vitals are collected for patient context and saved in the history log.</li>
                <li>Click <strong>'Generate Diagnostic Report'</strong> to evaluate.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("---")

# ----------------- Execution & Prediction -----------------
if predict_btn:
    # 1. Validation
    if not selected_symptoms_display:
        st.warning("⚠️ Input Validation Failed: Please select at least one symptom before running the prediction.")
    else:
        # Convert display symptom names back to their original dictionary keys
        selected_symptoms = [display_to_symptom_map[d] for d in selected_symptoms_display]
        
        # 2. Encode to binary vector
        input_vec = pd.DataFrame([create_input_vector(selected_symptoms, all_symptoms)], columns=all_symptoms)
        
        # 3. Model Prediction
        # Get probability outputs
        probabilities = model.predict_proba(input_vec)[0]
        
        # Determine highest probability class
        pred_idx = np.argmax(probabilities)
        pred_disease = le.classes_[pred_idx]
        confidence = probabilities[pred_idx] * 100
        
        # Get alternative predictions (top 3 alternatives, sorted)
        # Exclude the predicted disease itself
        sorted_indices = np.argsort(probabilities)[::-1]
        
        alternatives = []
        for idx in sorted_indices[1:4]:  # Next 3 top predictions
            alt_disease = le.classes_[idx]
            alt_prob = probabilities[idx] * 100
            if alt_prob > 0.01:  # Only list if it has a non-negligible probability
                alternatives.append((alt_disease, alt_prob))

        # 4. Save Query to Session State History
        symptom_list_str = ", ".join(selected_symptoms_display)
        st.session_state['history'].append({
            "Disease": pred_disease,
            "Confidence": f"{confidence:.1f}%",
            "Symptoms": symptom_list_str,
            "Vitals": f"{temp}°C | {bp_sys}/{bp_dia} mmHg"
        })

        # 5. Fetch recommendations
        recs = get_recommendations(pred_disease)

        # 6. Render Results Layout
        col_res, col_alt = st.columns([3, 2], gap="large")

        with col_res:
            st.markdown(
                f"""<div class="prediction-banner">
<div class="prediction-label">Primary Diagnostic Prediction</div>
<div class="prediction-title">{pred_disease}</div>
<div class="confidence-badge">{confidence:.1f}% Confidence Match</div>
</div>""",
                unsafe_allow_html=True
            )
            
        with col_alt:
            st.markdown("### ⚖️ Differential Diagnostics (Alternatives)")
            st.markdown("<div class='alt-container'>", unsafe_allow_html=True)
            
            if alternatives:
                for alt_name, alt_val in alternatives:
                    st.markdown(
                        f"""<div class="alt-row">
<div class="alt-info">
<span>{alt_name}</span>
<span>{alt_val:.1f}%</span>
</div>
<div class="alt-bar-bg">
<div class="alt-bar-fill" style="width: {alt_val}%;"></div>
</div>
</div>""",
                        unsafe_allow_html=True
                    )
            else:
                st.markdown("<div style='color: #64748b;'>No significant alternative diagnoses detected.</div>", unsafe_allow_html=True)
                
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<h3 style='margin-top: 30px;'>📋 Recommended Treatment & Support Plan</h3>", unsafe_allow_html=True)
        
        # Tabs for recommendation details
        tab_desc, tab_meds, tab_prec, tab_diet, tab_work = st.tabs([
            "📖 Clinical Description",
            "💊 Medications Plan",
            "🛡️ Safety Precautions",
            "🥗 Diet & Nutrition",
            "💪 Recommended Workouts"
        ])
        
        with tab_desc:
            st.markdown(
                f"""<div class="rec-card">
<div class="card-title">🔬 Disease Description</div>
<p style="color: #cbd5e1; font-size: 1.1rem; line-height: 1.6;">{recs["description"]}</p>
</div>""",
                unsafe_allow_html=True
            )
            
        with tab_meds:
            meds_html = "".join([f"<span class='chip'>{m}</span>" for m in recs["medications"]]) if recs["medications"] else "<p style='color: #94a3b8;'>No pharmacological recommendations available.</p>"
            st.markdown(
                f"""<div class="rec-card">
<div class="card-title">💊 Primary Medications</div>
<p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 15px;">*Always consult a doctor before starting any medication program.</p>
<div style="margin-top: 10px;">
{meds_html}
</div>
</div>""",
                unsafe_allow_html=True
            )
            
        with tab_prec:
            prec_html = ""
            if recs["precautions"]:
                for p in recs["precautions"]:
                    prec_html += f'<div class="precaution-item"><span class="precaution-icon">✔</span><span>{p}</span></div>'
            else:
                prec_html = "<p style='color: #94a3b8;'>No precautions provided.</p>"
                
            st.markdown(
                f"""<div class="rec-card">
<div class="card-title">🛡️ Patient Safety Precautions</div>
<div style="margin-top: 10px;">
{prec_html}
</div>
</div>""",
                unsafe_allow_html=True
            )
            
        with tab_diet:
            diet_html = "".join([f"<span class='chip' style='background: rgba(16, 185, 129, 0.15); color: #10b981; border-color: rgba(16, 185, 129, 0.3);'>{d}</span>" for d in recs["diets"]]) if recs["diets"] else "<p style='color: #94a3b8;'>No customized diet recommendation available.</p>"
            st.markdown(
                f"""<div class="rec-card">
<div class="card-title">🥗 Nutritional Guidelines</div>
<div style="margin-top: 10px;">
{diet_html}
</div>
</div>""",
                unsafe_allow_html=True
            )
            
        with tab_work:
            work_html = "".join([f"<span class='chip' style='background: rgba(139, 92, 246, 0.15); color: #a78bfa; border-color: rgba(139, 92, 246, 0.3);'>{w}</span>" for w in recs["workouts"]]) if recs["workouts"] else "<p style='color: #94a3b8;'>No specific exercise guidelines available.</p>"
            st.markdown(
                f"""<div class="rec-card">
<div class="card-title">💪 Physical Activity & Workout Guidelines</div>
<div style="margin-top: 10px;">
{work_html}
</div>
</div>""",
                unsafe_allow_html=True
            )


# ----------------- Patient Log / Query History -----------------
st.markdown("### 📜 Session Diagnostic Log (Query History)")
if st.session_state['history']:
    # Show history table
    history_df = pd.DataFrame(st.session_state['history'])
    
    # Style the table using markdown/st.dataframe
    st.dataframe(
        history_df,
        use_container_width=True,
        column_config={
            "Symptoms": st.column_config.TextColumn("Reported Symptoms", width="medium"),
            "Disease": st.column_config.TextColumn("Predicted Condition"),
            "Confidence": st.column_config.TextColumn("Model Confidence"),
            "Vitals": st.column_config.TextColumn("Recorded Vitals")
        }
    )
else:
    st.markdown("<p style='color: #64748b;'>No query logs recorded in this session. Start by selecting symptoms above.</p>", unsafe_allow_html=True)


# ----------------- Footer -----------------
st.markdown(
    """
    <div class="footer">
        <p>AuraMed Clinical System Core • Powered by Python, Scikit-learn, and Streamlit</p>
        <p style="font-size: 0.75rem; max-width: 900px; margin: 0 auto; line-height: 1.5; color: #475569;">
            Disclaimer: AuraMed is a prototype diagnostic helper designed to showcase machine learning capabilities. 
            It is based on a synthetic symptom-disease matrix and is not verified by clinical trials or medical regulatory bodies. 
            Do not use this app as a replacement for expert professional healthcare consultations.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
