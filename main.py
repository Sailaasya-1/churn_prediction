from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np
import os
from schemas import CustomerData, PredictionResponse, HealthResponse, RetrainResponse, FeatureContribution
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from groq import AsyncGroq
from dotenv import load_dotenv
load_dotenv()



# App Setup 
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecom customer will churn using ML."
                "Includes SHAP-style feature contributions and an optional "
                "LLM-generated plain-English explanation of the prediction.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model on Startup 
MODEL_PATH = "model/churn_model.pkl"
ENCODERS_PATH = "model/label_encoders.pkl"
FEATURES_PATH = "model/feature_names.pkl"
SCALER_PATH = "model/scaler.pkl"
BEST_NAME_PATH = "model/best_model_name.pkl"

model = None
label_encoders = None
feature_names = None
scaler = None
best_model_name = "Unknown"


def load_model():
    global model, label_encoders, feature_names, scaler, best_model_name
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        label_encoders = joblib.load(ENCODERS_PATH)
        feature_names = joblib.load(FEATURES_PATH)
        scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
        best_model_name = joblib.load(BEST_NAME_PATH) if os.path.exists(BEST_NAME_PATH) else "Unknown"
        print(f"✅ Model loaded: {best_model_name}")
    else:
        print("⚠️  No model found. Run train.py first.")


load_model()


# Helper: Preprocess Input 
def preprocess(data: CustomerData) -> pd.DataFrame:
    df = pd.DataFrame([data.dict()])
    for col, le in label_encoders.items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col])
            except ValueError:
                df[col] = 0  # unseen label fallback
    return df[feature_names]


def get_feature_contributions(X_processed: pd.DataFrame,customer_raw: CustomerData) -> list[FeatureContribution]:
    raw_dict = customer_raw.dict()

    # Works for RF/XGBoost (feature_importances_)
    # Falls back to Logistic Regression coefficients
    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
    elif hasattr(model, "coef_"):
        scores = np.abs(model.coef_[0])  # LR uses coefficients
    else:
        return []

    feature_impact = []
    for feat, score in zip(feature_names, scores):
        val = X_processed[feat].values[0]
        impact = "increases" if score > 0 else "decreases"
        raw_val = str(raw_dict.get(feat, round(float(val), 2)))
        feature_impact.append(
            FeatureContribution(
                feature=feat,
                value=raw_val,
                impact=impact,
                importance=round(float(score), 4)
            )
        )

    feature_impact.sort(key=lambda x: x.importance, reverse=True)
    return feature_impact[:3]

async def generate_llm_explanation(
    customer: CustomerData,
    prob: float,
    risk: str,
    top_factors: list[FeatureContribution]
) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return "LLM explanation unavailable: GROQ_API_KEY not set."

    factors_text = "\n".join(
        f"- {f.feature} = {f.value} ({f.impact} churn risk, importance: {f.importance})"
        for f in top_factors
    )

    prompt = f"""You are a customer retention analyst at a telecom company.

A machine learning model has predicted the following for a customer:
- Churn prediction: {"Will churn" if prob >= 0.5 else "Will NOT churn"}
- Churn probability: {round(prob * 100, 1)}%
- Risk level: {risk}

Top 3 factors driving this prediction:
{factors_text}

Additional customer context:
- Contract type: {customer.Contract}
- Tenure: {customer.tenure} months
- Monthly charges: ${customer.MonthlyCharges}
- Internet service: {customer.InternetService}
- Tech support: {customer.TechSupport}
- Online security: {customer.OnlineSecurity}

Write 2–3 plain-English sentences explaining WHY this customer is predicted to {"churn" if prob >= 0.5 else "stay"}.
Be specific, reference the actual feature values, and suggest one concrete retention action.
Do not use bullet points. Speak directly to a business stakeholder."""

    client = AsyncGroq(api_key=api_key)
    response = await client.chat.completions.create(
        model="llama-3.3-70b-versatile",   
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


# Helper: Risk Level 
def get_risk_level(prob: float) -> str:
    if prob < 0.3:
        return "Low"
    elif prob < 0.6:
        return "Medium"
    return "High"


# Routes 

@app.get("/", tags=["Root"])
def root():
    return {"message": "Churn Prediction API is running. Visit /docs for Swagger UI."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        version=f"1.0.0 ({best_model_name})"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_churn(
    customer: CustomerData,
    explain: bool = Query(default=False, description="Set true for LLM explanation")
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    try:
        X           = preprocess(customer)
        prob        = model.predict_proba(X)[0][1]
        prediction  = "Yes" if prob >= 0.5 else "No"
        risk        = get_risk_level(prob)
        top_factors = get_feature_contributions(X, customer)

        llm_explanation = None
        if explain:
            llm_explanation = await generate_llm_explanation(customer, prob, risk, top_factors)

        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=round(float(prob), 4),
            risk_level=risk,
            message=f"Customer has a {risk.lower()} risk of churning ({round(prob*100, 1)}% probability).",
            top_factors=top_factors,
            llm_explanation=llm_explanation,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/retrain", response_model=RetrainResponse, tags=["Model"])
def retrain_model():
    """Retrain all 3 models and save the best one."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier

        url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
        df = pd.read_csv(url)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.dropna(inplace=True)
        df.drop(columns=["customerID"], inplace=True)

        new_encoders = {}
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        cat_cols.remove("Churn")
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            new_encoders[col] = le

        df["Churn"] = (df["Churn"] == "Yes").astype(int)
        X = df.drop(columns=["Churn"])
        y = df["Churn"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        new_scaler = StandardScaler()
        X_train_scaled = new_scaler.fit_transform(X_train)
        X_test_scaled = new_scaler.transform(X_test)

        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

        candidates = {
            "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), X_train_scaled, X_test_scaled),
            "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"), X_train, X_test),
            "XGBoost": (XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                      scale_pos_weight=neg/pos, use_label_encoder=False,
                                      eval_metric="logloss", random_state=42), X_train, X_test),
        }

        results = {}
        for name, (m, Xtr, Xte) in candidates.items():
            m.fit(Xtr, y_train)
            auc = roc_auc_score(y_test, m.predict_proba(Xte)[:, 1])
            results[name] = {"model": m, "roc_auc": auc}

        best = max(results, key=lambda k: results[k]["roc_auc"])
        best_m = results[best]["model"]
        best_score = results[best]["roc_auc"]

        os.makedirs("model", exist_ok=True)
        joblib.dump(best_m, MODEL_PATH)
        joblib.dump(new_encoders, ENCODERS_PATH)
        joblib.dump(list(X.columns), FEATURES_PATH)
        joblib.dump(new_scaler, SCALER_PATH)
        joblib.dump(best, BEST_NAME_PATH)
        load_model()

        return RetrainResponse(
            status="success",
            roc_auc=round(best_score, 4),
            message=f"Best model: {best} | ROC-AUC: {round(best_score, 4)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))