"""Run the model search and print held-out evaluation metrics."""
import json
from ml_model import DATA_PATH, train_and_evaluate
if __name__ == "__main__":
    result=train_and_evaluate(DATA_PATH)
    print(json.dumps({"selected_model":result["model_name"],"metrics":result["metrics"],"comparisons":result["comparisons"],"rows":result["rows"],"dataset_note":result["dataset_note"]},indent=2))
