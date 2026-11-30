from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             precision_score, recall_score, f1_score, average_precision_score)
from sklearn.inspection import permutation_importance
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "enterprise_customer_churn.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
target = "Churn"
id_col = "Customer_ID"
X = df.drop(columns=[target, id_col])
y = df[target]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, df[id_col], test_size=0.25, random_state=42, stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=350, max_depth=12, min_samples_leaf=4,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
}
rows = []
fitted = {}
for name, estimator in models.items():
    model = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = model.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, score),
        "PR_AUC": average_precision_score(y_test, score)
    })
    fitted[name] = (model, pred, score)

metrics = pd.DataFrame(rows).sort_values(["Recall","PR_AUC"], ascending=False)
metrics.to_csv(OUT/"model_comparison.csv", index=False)
print("\nMODEL COMPARISON\n", metrics.to_string(index=False))

# Choose model based on recall for this retention-screening use case; validate capacity before operational use.
best_name = metrics.iloc[0]["Model"]
best_model, best_pred, best_score = fitted[best_name]
print(f"\nSelected model for demonstration: {best_name}")
print("\nCLASSIFICATION REPORT\n", classification_report(y_test, best_pred, zero_division=0))
print("\nCONFUSION MATRIX\n", confusion_matrix(y_test, best_pred))
print("ROC-AUC:", round(roc_auc_score(y_test, best_score), 4))

# Test-set prediction file for evaluation and a full-population scoring file for demonstration.
test_output = pd.DataFrame({
    "Customer_ID": id_test.values,
    "Actual_Churn": y_test.values,
    "Predicted_Churn": best_pred,
    "Churn_Probability": best_score
}).sort_values("Churn_Probability", ascending=False)
test_output.to_csv(OUT/"test_predictions.csv", index=False)

all_scores = best_model.predict_proba(X)[:, 1]
watch = df[[id_col,"Industry","Customer_Tenure_Months","Monthly_Revenue_NGN","Contract_Type",
            "Network_Downtime_Hours_90D","Complaints_Last_90_Days","Average_Payment_Delay_Days",
            "Usage_Change_Percent","SLA_Breach_Count_90D","Support_Tickets_90D"]].copy()
watch["Churn_Probability"] = all_scores
watch["Risk_Band"] = pd.cut(
    watch["Churn_Probability"], bins=[-0.001,0.30,0.60,1.001],
    labels=["Low","Medium","High"]
).astype(str)
watch["Suggested_Action"] = np.select(
    [watch["Risk_Band"].eq("High"), watch["Risk_Band"].eq("Medium")],
    ["Urgent account review; investigate service and commercial issues",
     "Proactive check-in; review usage, billing and service experience"],
    default="Maintain service quality and routine account engagement"
)
watch.sort_values(["Churn_Probability","Monthly_Revenue_NGN"], ascending=False).to_csv(
    OUT/"enterprise_churn_watchlist.csv", index=False
)
joblib.dump(best_model, OUT/"churn_model.joblib")
print(f"\nSaved watchlist for {len(watch):,} customers to {OUT/'enterprise_churn_watchlist.csv'}")
print("Reminder: probabilities and risk bands are training outputs, not certainty or an automatic decision.")
