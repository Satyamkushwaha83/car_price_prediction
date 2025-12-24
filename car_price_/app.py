from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load artifacts (model, columns, scaler if present)
MODEL_PATH = "best_car_price_model.joblib"
COLUMNS_PATH = "model_columns.joblib"
SCALER_PATH = "scaler.joblib"

model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)  # list of str

scaler = None
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)

# Helper: build input DataFrame in training format
def build_input_df(input_dict):
    # 1) make df
    df = pd.DataFrame([input_dict])

    # 2) get dummies for categorical fields present in this single row
    df = pd.get_dummies(df)

    # 3) add missing columns from model_columns with 0
    for c in model_columns:
        if c not in df.columns:
            df[c] = 0

    # 4) ensure correct order
    df = df[model_columns]

    return df

@app.route("/", methods=["GET"])
def index():
    # Render simple form. You can expand options here for dropdowns.
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Collect inputs from form (strings -> convert to appropriate types)
    # For simplicity we read all fields as strings and convert numerics.
    # If user leaves optional field empty, we skip/omit them so build_input_df will fill zeros.
    inp = {}
    # Categorical fields (example names: adjust if your training used different category names)
    # form field names should match keys used below (see HTML)
    categorical_fields = [
        'fueltype', 'aspiration', 'doornumber', 'carbody',
        'drivewheel', 'enginelocation', 'enginetype',
        'cylindernumber', 'fuelsystem'
    ]
    numeric_fields = [
        'wheelbase', 'carlength', 'carwidth', 'curbweight',
        'enginesize', 'boreratio', 'horsepower', 'citympg', 'highwaympg'
    ]

    # read categorical inputs (if provided)
    for f in categorical_fields:
        val = request.form.get(f)
        if val and val.strip() != "":
            inp[f] = val.strip()

    # read numeric inputs (convert if provided)
    for f in numeric_fields:
        val = request.form.get(f)
        if val and val.strip() != "":
            try:
                # allow floats and ints
                if "." in val:
                    inp[f] = float(val)
                else:
                    inp[f] = int(val)
            except:
                # if conversion fails, ignore field
                pass

    # Build prepared dataframe
    X_new = build_input_df(inp)

    # Scale if scaler exists
    if scaler is not None:
        X_pred = scaler.transform(X_new)
    else:
        X_pred = X_new.values

    # Predict
    predicted = model.predict(X_pred)[0]

    # Round/format
    predicted = round(float(predicted), 2)

    return render_template("index.html", prediction_text=f"Predicted Price: ₹ {predicted}", input=inp)

if __name__ == "__main__":
    app.run(debug=True)
