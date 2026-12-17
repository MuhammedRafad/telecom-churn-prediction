"""Telecom churn - corrected training script.
Fixes: (1) split BEFORE SMOTE, SMOTE only on training data (no leakage)
       (2) no scaling, so the saved model and the app use the same raw numbers
Run:  python train_model.py   -> creates rf_model.pkl, label_encoders.pkl, onehot_encoder.pkl
"""
import joblib, pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop("customerID", axis=1)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())

# label encode binary columns
label_encoders = {}
for c in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
    label_encoders[c] = LabelEncoder().fit(df[c])
    df[c] = label_encoders[c].transform(df[c])

# one-hot encode multi-class columns (same order the app uses)
ohe_cols = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
ohe = OneHotEncoder(drop="first", sparse_output=False).fit(df[ohe_cols])
encoded = pd.DataFrame(ohe.transform(df[ohe_cols]), columns=ohe.get_feature_names_out(), index=df.index)
df = pd.concat([df.drop(ohe_cols, axis=1), encoded], axis=1)

x = df.drop("Churn", axis=1)
y = df["Churn"].map({"Yes": 1, "No": 0})

# 1) SPLIT FIRST (stratified keeps the same churn % in train and test)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# 2) SMOTE on TRAINING data only
x_res, y_res = SMOTE(random_state=42).fit_resample(x_train, y_train)

# baseline for comparison
lr = LogisticRegression(max_iter=2000).fit(x_train, y_train)
print("Logistic Regression (no SMOTE) accuracy:", round(accuracy_score(y_test, lr.predict(x_test)) * 100, 2))

# tune Random Forest with cross-validation (on the resampled training data)
grid = GridSearchCV(RandomForestClassifier(random_state=42),
                    {"n_estimators": [100, 200], "max_depth": [8, 12, None]},
                    cv=5, scoring="f1", n_jobs=-1).fit(x_res, y_res)
rf = grid.best_estimator_
print("Best params:", grid.best_params_)

pred = rf.predict(x_test)
print("Random Forest test accuracy:", round(accuracy_score(y_test, pred) * 100, 2))
print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))

joblib.dump(rf, "rf_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(ohe, "onehot_encoder.pkl")
print("Saved rf_model.pkl, label_encoders.pkl, onehot_encoder.pkl")
