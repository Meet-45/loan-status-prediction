import pandas as pd
from django.shortcuts import render
from joblib import load

# Load ML files (load once)
model = load("status/ml/randomforest.pkl")
scaler = load("status/ml/scaler.pkl")
columns = load("status/ml/columns.pkl")

# Extra safety: clean column names
columns = [c.strip() for c in columns]

def home(request):
    result = None

    if request.method == "POST":
        data = {
            "no_of_dependents": int(request.POST["no_of_dependents"]),
            "education": int(request.POST["education"]),
            "self_employed": int(request.POST["self_employed"]),
            "income_annum": float(request.POST["income_annum"]),
            "loan_amount": float(request.POST["loan_amount"]),
            "loan_term": float(request.POST["loan_term"]),
            "cibil_score": float(request.POST["cibil_score"]),
            "residential_assets_value": float(request.POST["residential_assets_value"]),
            "commercial_assets_value": float(request.POST["commercial_assets_value"]),
            "luxury_assets_value": float(request.POST["luxury_assets_value"]),
            "bank_asset_value": float(request.POST["bank_asset_value"]),
        }

        # Create DataFrame in correct order
        df = pd.DataFrame([data])
        df = df[columns]

        # Scale
        df_scaled = scaler.transform(df)

        # Predict (IMPORTANT FIX)
        raw_pred = model.predict(df_scaled)[0]
        pred = str(raw_pred).strip()   # 🔥 FIXES ' Rejected' issue

        print("RAW MODEL OUTPUT:", raw_pred)
        print("CLEANED OUTPUT:", pred)

        # Final decision
        if pred == "Approved":
            result = "✅ Loan Approved"
        else:
            result = "❌ Loan Not Approved"

    return render(request, "status/home.html", {"result": result})
