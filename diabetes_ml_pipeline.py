
import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


df = pd.read_csv(r"E:\moviee\test_folder\diabetes.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)


X = df.drop("Outcome", axis=1)
y = df["Outcome"]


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


full_pipeline = Pipeline(steps=[
    ("zero_to_nan", FunctionTransformer(replace_zeros_with_nan)),
    ("imputer", SimpleImputer(strategy="median")),
    ("outlier_clip", FunctionTransformer(iqr_clip)),
    ("feature_engineering", FunctionTransformer(feature_engineering)),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ))
])


full_pipeline.set_output(transform="pandas")



print("\nModel Selected: Random Forest")
print("Reason: Works well on tabular medical data, handles non-linearity and feature interactions.")


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


full_pipeline.fit(X_train, y_train)
print("\nModel trained successfully!")


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    full_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("\nCross-Validation Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())
print("CV Std Dev:", cv_scores.std())


param_dist = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 5, 10, 15],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"]
}

random_search = RandomizedSearchCV(
    full_pipeline,
    param_dist,
    n_iter=20,
    scoring="accuracy",
    cv=cv,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print("\nBest CV Score:", random_search.best_score_)
print("Best Parameters:", random_search.best_params_)


best_model = random_search.best_estimator_
print("\nBest model selected based on hyperparameter tuning.")


y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print("\nTest Set Performance:")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("ROC AUC  :", roc_auc_score(y_test, y_proba))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


with open("diabetes_best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("\n Model saved successfully as diabetes_best_model.pkl")
