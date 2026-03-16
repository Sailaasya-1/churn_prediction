import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
import optuna
import joblib
import os

optuna.logging.set_verbosity(optuna.logging.WARNING)  # suppress noisy logs

# Load Data 
print("Loading dataset...")
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

# Clean Data 
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df.drop(columns=["customerID"], inplace=True)

# Encode Categoricals
label_encoders = {}
cat_cols = df.select_dtypes(include="object").columns.tolist()
cat_cols.remove("Churn")

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

df["Churn"] = (df["Churn"] == "Yes").astype(int)

# Train/Test Split 
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale for Logistic Regression 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Class Imbalance Weight
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f" Class ratio (neg/pos): {scale_pos_weight:.2f}")

N_TRIALS = 30  # increase for better tuning, decrease for speed

# OPTUNA OBJECTIVE FUNCTIONS


def objective_lr(trial):
    C = trial.suggest_float("C", 1e-3, 10.0, log=True)
    solver = trial.suggest_categorical("solver", ["lbfgs", "saga"])
    model = LogisticRegression(C=C, solver=solver, penalty="l2", max_iter=1000, random_state=42)
    return cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="roc_auc").mean()


def objective_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        class_weight="balanced",
        random_state=42
    )
    return cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean()


def objective_xgb(trial):
    model = XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-5, 1.0, log=True),
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    )
    return cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean()


# RUN OPTUNA TUNING FOR ALL 3 MODELS


print("\n" + "="*55)
print("       OPTUNA HYPERPARAMETER TUNING")
print("="*55)

tuning_configs = [
    ("Logistic Regression", objective_lr),
    ("Random Forest",       objective_rf),
    ("XGBoost",             objective_xgb),
]

best_params_all = {}

for name, objective in tuning_configs:
    print(f"\n🔍 Tuning {name} ({N_TRIALS} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_params_all[name] = study.best_params
    print(f"   Best CV ROC-AUC : {study.best_value:.4f}")
    print(f"   Best Params     : {study.best_params}")


# ══════════════════════════════════════════════════════════
# TRAIN FINAL MODELS WITH BEST PARAMS
# ══════════════════════════════════════════════════════════

print("\n" + "="*55)
print("     FINAL TRAINING WITH BEST PARAMS")
print("="*55)

results = {}

# ── Logistic Regression ────────────────────────────────────
print("\n🔧 Training Logistic Regression (tuned)...")
p = best_params_all["Logistic Regression"]
lr = LogisticRegression(**p, max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:, 1])
results["Logistic Regression"] = {"model": lr, "roc_auc": lr_auc}
print(f"   ROC-AUC : {lr_auc:.4f}")
print(classification_report(y_test, lr.predict(X_test_scaled)))

# ── Random Forest 
print("\n Training Random Forest (tuned)...")
p = best_params_all["Random Forest"]
rf = RandomForestClassifier(**p, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
results["Random Forest"] = {"model": rf, "roc_auc": rf_auc}
print(f"   ROC-AUC : {rf_auc:.4f}")
print(classification_report(y_test, rf.predict(X_test)))

# XGBoost 
print("\n🔧 Training XGBoost (tuned)...")
p = best_params_all["XGBoost"]
xgb = XGBClassifier(
    **p,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0
)
xgb.fit(X_train, y_train)
xgb_auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
results["XGBoost"] = {"model": xgb, "roc_auc": xgb_auc}
print(f"   ROC-AUC : {xgb_auc:.4f}")
print(classification_report(y_test, xgb.predict(X_test)))


# Pick best model based on ROC-AUC and save artifacts

print("="*55)
best_name = max(results, key=lambda k: results[k]["roc_auc"])
best_model = results[best_name]["model"]
best_auc = results[best_name]["roc_auc"]

print(f"\n🏆 Best Model : {best_name}")
print(f"   ROC-AUC   : {best_auc:.4f}")
print("="*55)

print("\n📊 Final Summary:")
print(f"  {'Model':<25} {'ROC-AUC':>10}")
print(f"  {'-'*35}")
for name, res in results.items():
    marker = " ✅" if name == best_name else ""
    print(f"  {name:<25} {res['roc_auc']:>10.4f}{marker}")

# ── Save Artifacts ─────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(best_model, "model/churn_model.pkl")
joblib.dump(label_encoders, "model/label_encoders.pkl")
joblib.dump(list(X.columns), "model/feature_names.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(best_name, "model/best_model_name.pkl")
joblib.dump(best_params_all, "model/best_params.pkl")

print(f"\n✅ Best model ({best_name}) saved to model/churn_model.pkl")
print(f"✅ Best params saved to model/best_params.pkl")