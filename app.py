
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "breast_cancer_model.pkl"
DATA_PATH = BASE_DIR / "data" / "raw" / "breast-cancer.csv"

# -----------------------------------
# LOAD MODEL AND FEATURE INFORMATION
# -----------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_feature_info():
    data = pd.read_csv(DATA_PATH)
    features = data.drop(columns=["id", "diagnosis"])
    return features.columns.tolist(), features.median()

model = load_model()
feature_names, default_values = load_feature_info()

# -----------------------------------
# HEADER
# -----------------------------------

st.title("🔬 Breast Cancer Classification System")

st.write(
    "An educational machine learning application "
    "that classifies samples using cell-nucleus measurements."
)

st.warning(
    "Educational prototype only. This application is not "
    "a medical diagnostic tool. Do not use its predictions "
    "to make healthcare decisions."
)

st.divider()

# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------

def make_predictions(data):

    if not all(col in data.columns for col in feature_names):
        raise ValueError("The input is missing one or more required features.")

    data = data[feature_names].copy()

    if data.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in feature_names):
        raise ValueError("All 30 measurements must be numerical.")

    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Input contains invalid numerical values.")

    predictions = model.predict(data)
    probabilities = model.predict_proba(data)

    results = pd.DataFrame({
        "Prediction": [
            "Malignant" if p == 1 else "Benign"
            for p in predictions
        ],
        "Benign Probability (%)": probabilities[:, 0] * 100,
        "Malignant Probability (%)": probabilities[:, 1] * 100
    })

    return results

# -----------------------------------
# APPLICATION TABS
# -----------------------------------

manual_tab, csv_tab = st.tabs([
    "Manual Prediction",
    "CSV Batch Prediction"
])

# -----------------------------------
# MANUAL PREDICTION
# -----------------------------------

with manual_tab:

    st.subheader("Enter the 30 measurements")

    st.info(
        "Enter measurements using the same definitions and "
        "units as the Wisconsin Diagnostic dataset."
    )

    with st.form("manual_prediction_form"):

        input_values = {}

        for feature in feature_names:

            input_values[feature] = st.number_input(
                feature,
                value=float(default_values[feature]),
                format="%.6f",
                key=f"input_{feature}"
            )

        submitted = st.form_submit_button(
            "Predict Classification",
            type="primary"
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        try:
            result = make_predictions(input_df)

            st.subheader("Prediction Result")

            prediction = result.iloc[0]["Prediction"]

            if prediction == "Malignant":
                st.error("Model prediction: Malignant")
            else:
                st.success("Model prediction: Benign")

            col1, col2 = st.columns(2)

            col1.metric(
                "Benign probability",
                f"{result.iloc[0]['Benign Probability (%)']:.2f}%"
            )

            col2.metric(
                "Malignant probability",
                f"{result.iloc[0]['Malignant Probability (%)']:.2f}%"
            )

        except Exception as error:
            st.error(str(error))

# -----------------------------------
# CSV BATCH PREDICTION
# -----------------------------------

with csv_tab:

    st.subheader("Upload a CSV file")

    st.write(
        "Upload a CSV containing the 30 numerical feature columns. "
        "An optional ID column is allowed."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_data = pd.read_csv(uploaded_file)

            if "id" in uploaded_data.columns:
                uploaded_data = uploaded_data.drop(columns=["id"])

            if "diagnosis" in uploaded_data.columns:
                uploaded_data = uploaded_data.drop(columns=["diagnosis"])

            results = make_predictions(uploaded_data)

            output = pd.concat(
                [
                    uploaded_data.reset_index(drop=True),
                    results
                ],
                axis=1
            )

            st.success(
                f"Successfully processed {len(output)} samples."
            )

            st.dataframe(output, use_container_width=True)

            csv_download = output.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download prediction results",
                data=csv_download,
                file_name="breast_cancer_predictions.csv",
                mime="text/csv"
            )

        except Exception as error:
            st.error(f"Could not process CSV: {error}")

# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Built using Python, Pandas, Scikit-learn and Streamlit. "
    "Research and educational use only."
)
