from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).with_name("heart.csv")
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


@st.cache_resource
def train_model():
    df = pd.read_csv(DATA_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[NUMERIC_COLUMNS] = scaler.fit_transform(X_scaled[NUMERIC_COLUMNS])
    X_encoded = pd.get_dummies(X_scaled, columns=CATEGORICAL_COLUMNS)

    model = RandomForestClassifier(n_estimators=90, random_state=42)
    model.fit(X_encoded, y)
    return model, scaler, X_encoded.columns


def prepare_input(patient_data, scaler, training_columns):
    patient = pd.DataFrame([patient_data])
    patient[NUMERIC_COLUMNS] = scaler.transform(patient[NUMERIC_COLUMNS])
    patient = pd.get_dummies(patient, columns=CATEGORICAL_COLUMNS)
    return patient.reindex(columns=training_columns, fill_value=0)


def main():
    st.set_page_config(page_title="Heart Disease Prediction", page_icon="heart")
    st.title("Heart Disease Prediction")
    st.write(
        "Enter patient details to estimate heart disease risk using the Random Forest "
        "model from the notebook."
    )

    model, scaler, training_columns = train_model()

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=50)
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox(
                "Chest pain type",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Typical angina",
                    1: "Atypical angina",
                    2: "Non-anginal pain",
                    3: "Asymptomatic",
                }[x],
            )
            trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220, value=120)
            chol = st.number_input("Serum cholesterol (mg/dl)", min_value=100, max_value=600, value=240)

        with col2:
            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dl",
                options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            restecg = st.selectbox(
                "Resting ECG result",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "Normal",
                    1: "ST-T abnormality",
                    2: "Left ventricular hypertrophy",
                }[x],
            )
            thalach = st.number_input("Maximum heart rate achieved", min_value=60, max_value=220, value=150)
            exang = st.selectbox(
                "Exercise-induced angina",
                options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

        with col3:
            slope = st.selectbox(
                "ST slope",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "Upsloping",
                    1: "Flat",
                    2: "Downsloping",
                }[x],
            )
            ca = st.selectbox("Major vessels colored by fluoroscopy", options=[0, 1, 2, 3, 4])
            thal = st.selectbox(
                "Thalassemia",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Unknown",
                    1: "Fixed defect",
                    2: "Normal",
                    3: "Reversible defect",
                }[x],
            )

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        patient_data = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
        features = prepare_input(patient_data, scaler, training_columns)
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][prediction])

        if prediction == 1:
            st.error(f"Prediction: Heart disease detected ({probability:.1%} model confidence)")
        else:
            st.success(f"Prediction: No heart disease detected ({probability:.1%} model confidence)")

        st.caption(
            "This app is for educational purposes only and is not a medical diagnosis. "
            "Consult a qualified healthcare professional for medical advice."
        )


if __name__ == "__main__":
    main()
