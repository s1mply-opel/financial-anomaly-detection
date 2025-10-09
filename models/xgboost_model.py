import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("./data/fraud_dataset_1.csv")

unique_companies = df["Company"].unique()
train_companies, test_companies = train_test_split(unique_companies, test_size=0.2, random_state=42)

train_df = df[df["Company"].isin(train_companies)].copy()
test_df = df[df["Company"].isin(test_companies)].copy()

feature_cols = [col for col in df.columns if col not in ["id", "isFraud", "fraudType", "Company"]]
scaler = StandardScaler()
train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
test_df[feature_cols] = scaler.transform(test_df[feature_cols])

param = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "learning_rate": 0.21,
    "max_depth": 5,
    "verbosity": 0,
}
booster = None
num_boost_round = 1

for company in train_companies:
    company_data = train_df[train_df["Company"] == company]
    X = company_data[feature_cols].values
    y = company_data["isFraud"].values
    dtrain = xgb.DMatrix(X, label=y)
    if booster is None:
        booster = xgb.train(param, dtrain, num_boost_round=num_boost_round)
    else:
        booster = xgb.train(param, dtrain, num_boost_round=num_boost_round, xgb_model=booster)

X_test = test_df[feature_cols].values
y_test = test_df["isFraud"].values

dtest = xgb.DMatrix(X_test)
y_pred_prob = booster.predict(dtest)
y_pred = (y_pred_prob > 0.5).astype(int)

print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred), end = "\n\n")

print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
