"""Run the model search and print held-out evaluation metrics."""
import json
from ml_model import DATA_PATH, train_and_evaluate, predict_probability
if __name__ == "__main__":
    result=train_and_evaluate(DATA_PATH)
    sample = {"Pregnancies": 1, "Glucose": 110, "BloodPressure": 70, "SkinThickness": 25, "Insulin": 100, "BMI": 27.0, "DiabetesPedigreeFunction": 0.4, "Age": 30}
    prediction_smoke_test = predict_probability(result, sample)
    print(json.dumps({"selected_model":result["model_name"],"metrics":result["metrics"],"comparisons":result["comparisons"],"rows":result["rows"],"prediction_smoke_test":prediction_smoke_test,"dataset_note":result["dataset_note"]},indent=2))
