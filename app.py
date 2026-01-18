import pickle
import pandas as pd
import numpy as np
import gradio as gr


zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def replace_zeros_with_nan(X):
    X = X.copy()
    for col in zero_as_missing_cols:
        X[col] = X[col].replace(0, np.nan)
    return X

def iqr_clip(X):
    X = X.copy()
    for col in X.columns:
        q1 = X[col].quantile(0.25)
        q3 = X[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        X[col] = X[col].clip(low, high)
    return X

def feature_engineering(X):
    X = X.copy()
    eps = 1e-6
    X["Glucose_BMI"] = X["Glucose"] / (X["BMI"] + eps)
    X["Age_BMI"] = X["Age"] * X["BMI"]
    X["Insulin_Glucose"] = X["Insulin"] / (X["Glucose"] + eps)
    X["Preg_Age"] = X["Pregnancies"] / (X["Age"] + eps)
    return X


with open("diabetes_best_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    dpf,
    age
):
   
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        return f" Diabetes Detected\nProbability: {probability:.2f}"
    else:
        return f" No Diabetes Detected\nProbability: {probability:.2f}"


interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies", value=0),
        gr.Number(label="Glucose Level", value=120),
        gr.Number(label="Blood Pressure", value=70),
        gr.Number(label="Skin Thickness", value=20),
        gr.Number(label="Insulin Level", value=80),
        gr.Number(label="BMI", value=25.0),
        gr.Number(label="Diabetes Pedigree Function", value=0.5),
        gr.Number(label="Age", value=30)
    ],
    outputs=gr.Textbox(label="Prediction Result"),
    title="Diabetes Prediction System",
    description="Enter patient health details to predict diabetes using a trained Machine Learning model."
)


if __name__ == "__main__":
    print("Starting Gradio app...")
    interface.launch(share=False, server_name="127.0.0.1", server_port=7860)
