# Customer Churn Prediction 

A production-style REST API built with **FastAPI** that predicts whether a telecom customer will churn.  
Trains **3 models**, compares them automatically, and serves the best one.

---

## Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | Baseline, scaled features |
| Random Forest | `class_weight="balanced"` for imbalance |
| XGBoost | `scale_pos_weight` for imbalance — usually wins |

Training automatically picks the best model by **ROC-AUC** and saves it.  
Expected results:
```
  Model                     ROC-AUC
  -----------------------------------
  Logistic Regression        ~0.820
  Random Forest              ~0.831
  XGBoost                    ~0.847 
```

---

## Project Structure

```
fastapi-churn/
├── main.py            # FastAPI app 
├── schemas.py         # Pydantic input/output models
├── train.py           # Trains 3 models, saves the best
├── requirements.txt   # Dependencies
├── Dockerfile         # Container setup
├── model/             # Auto-generated after training
│   ├── churn_model.pkl       # Best model
│   ├── label_encoders.pkl    # Categorical encoders
│   ├── feature_names.pkl     # Feature order
│   ├── scaler.pkl            # StandardScaler (for LR)
│   └── best_model_name.pkl   # Name of winning model
└── README.md
```

---

## Endpoints

| Method | Endpoint   | Description                          |
|--------|------------|--------------------------------------|
| GET    | `/`        | Root welcome message                 |
| GET    | `/health`  | API status + which model is loaded   |
| POST   | `/predict` | Predict churn for a customer         |
| POST   | `/retrain` | Retrain all 3 models, save the best  |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train all 3 models
```bash
python train.py
```

### 3. Run the API
```bash
uvicorn main:app --reload
```

### 4. Open Swagger UI
Visit: http://localhost:8000/docs

---

## Run with Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## Dataset
IBM Telco Customer Churn  loaded directly via URL.

 "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"