from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    income = int(request.form["income"])
    age = int(request.form["age"])
    experience = int(request.form["experience"])
    job_years = int(request.form["job_years"])
    house_years = int(request.form["house_years"])

    married = int(request.form["married"])
    house = int(request.form["house"])
    car = int(request.form["car"])

    data = np.array([[
        income,
        age,
        experience,
        job_years,
        house_years,
        married,
        house,
        car
    ]])

    prediction = model.predict(data)

    probability = model.predict_proba(data)[0][1] * 100

    if prediction[0] == 1:
        result = "HIGH RISK CUSTOMER"
        color = "red"
    else:
        result = "LOW RISK CUSTOMER"
        color = "green"

    return render_template(
        "index.html",
        prediction_text=result,
        probability=round(probability, 2),
        color=color
    )

if __name__ == "__main__":
    app.run(debug=True)