from flask import Flask, render_template, request

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    data = CustomData(
        CreditScore=int(request.form.get("CreditScore")),
        Geography=request.form.get("Geography"),
        Gender=request.form.get("Gender"),
        Age=int(request.form.get("Age")),
        Tenure=int(request.form.get("Tenure")),
        Balance=float(request.form.get("Balance")),
        NumOfProducts=int(request.form.get("NumOfProducts")),
        HasCrCard=int(request.form.get("HasCrCard")),
        IsActiveMember=int(request.form.get("IsActiveMember")),
        EstimatedSalary=float(request.form.get("EstimatedSalary")),
    )
    pred_df = data.get_data_as_data_frame()

    probability, prediction = PredictPipeline().predict(pred_df)

    result = "Likely to leave" if prediction[0] == 1 else "Likely to stay"
    return render_template(
        "home.html",
        result=result,
        probability=round(probability[0] * 100, 1),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)