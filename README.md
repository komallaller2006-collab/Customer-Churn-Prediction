# Customer Churn Prediction

## Setup

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe src\\main.py
.\\.venv\\Scripts\\python.exe -m streamlit run app.py
```

The training script creates `model/churn_model.pkl` from `data/raw/Telco_customer_churn.csv`.
