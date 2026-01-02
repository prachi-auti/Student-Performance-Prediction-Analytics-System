from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(BASE_DIR, "..", "ml", "student_model.pkl")
model = joblib.load(MODEL_PATH)

CSV_PATH = os.path.join(BASE_DIR, "student_data.csv")

# ✅ FIX EMPTY CSV ISSUE
if (not os.path.exists(CSV_PATH)) or os.path.getsize(CSV_PATH) == 0:
    df = pd.DataFrame(columns=[
        "Attendance", "StudyHours", "InternalMarks", "Prediction", "Category"
    ])
    df.to_csv(CSV_PATH, index=False)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    attendance = float(request.form["attendance"])
    study_hours = float(request.form["study_hours"])
    internal_marks = float(request.form["internal_marks"])

    pred = model.predict([[attendance, study_hours, internal_marks]])[0]

    if pred == 1:
        result = "PASS"
        category = "Good Performance"
    else:
        result = "FAIL"
        category = "Needs Improvement"

    new_row = {
        "Attendance": attendance,
        "StudyHours": study_hours,
        "InternalMarks": internal_marks,
        "Prediction": result,
        "Category": category
    }

    df = pd.read_csv(CSV_PATH)
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(CSV_PATH, index=False)

    return render_template(
        "result.html",
        prediction=result,
        category=category
    )

if __name__ == "__main__":
    app.run(debug=True)
