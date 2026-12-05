"""Educational diabetes classification; not a clinical risk calculator."""
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "diabetes.csv"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURE_LABELS = {
    "Pregnancies": "Pregnancies", "Glucose": "2-hour glucose (mg/dL)",
    "BloodPressure": "Diastolic blood pressure (mmHg)", "SkinThickness": "Triceps skinfold (mm)",
    "Insulin": "2-hour serum insulin (µU/mL)", "BMI": "BMI (kg/m²)",
    "DiabetesPedigreeFunction": "Family-history indicator score", "Age": "Age (years)",
}

def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = set(FEATURES + [TARGET])
    if required.difference(frame.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required.difference(frame.columns))}")
    frame = frame[FEATURES + [TARGET]].copy()
    for col in FEATURES + [TARGET]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=[TARGET])
    frame = frame[frame[TARGET].isin([0, 1])]
    frame[ZERO_AS_MISSING] = frame[ZERO_AS_MISSING].replace(0, np.nan)
    if frame.empty or frame[TARGET].nunique() != 2:
        raise ValueError("Dataset must contain both target classes.")
    return frame

def risk_band(probability: float) -> tuple[str, str]:
    # Display-only cutoffs, not clinical thresholds.
    if probability < 0.30:
        return "low", "success"
    if probability < 0.60:
        return "moderate", "warning"
    return "high", "danger"

def _pipeline(estimator):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", estimator)])

def build_searches(seed: int = 42):
    return {
        "Logistic Regression": (_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)), {"model__C": [0.1, 1.0, 10.0]}),
        "Random Forest": (_pipeline(RandomForestClassifier(random_state=seed)), {"model__n_estimators": [200, 400], "model__max_depth": [None, 6], "model__min_samples_leaf": [1, 3]}),
        "Support Vector Machine": (_pipeline(SVC(probability=True, class_weight="balanced", random_state=seed)), {"model__C": [0.5, 1.0, 2.0], "model__kernel": ["rbf"]}),
        "K-Nearest Neighbors": (_pipeline(KNeighborsClassifier()), {"model__n_neighbors": [5, 9, 15], "model__weights": ["uniform", "distance"]}),
        "Decision Tree": (_pipeline(DecisionTreeClassifier(random_state=seed)), {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [2, 5]}),
        "Gradient Boosting": (_pipeline(GradientBoostingClassifier(random_state=seed)), {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1], "model__max_depth": [1, 2]}),
    }

def train_and_evaluate(path: str | Path = DATA_PATH, random_state: int = 42) -> dict[str, Any]:
    data = load_dataset(path)
    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    comparisons, best_name, best_search = [], None, None
    for name, (pipeline, grid) in build_searches(random_state).items():
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True, error_score="raise")
        search.fit(X_train, y_train)
        comparisons.append({"model": name, "cv_roc_auc": float(search.best_score_), "best_params": search.best_params_})
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name, best_search = name, search
    calibrated = CalibratedClassifierCV(estimator=best_search.best_estimator_, method="sigmoid", cv=cv)
    calibrated.fit(X_train, y_train)
    # The held-out test set is used only once, after selection and calibration.
    probabilities = calibrated.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
    }
    comparisons.sort(key=lambda row: row["cv_roc_auc"], reverse=True)
    return {
        "model": calibrated, "model_name": best_name, "metrics": metrics,
        "comparisons": comparisons, "rows": int(len(data)),
        "positive_rows": int(y.sum()), "negative_rows": int((1-y).sum()),
        "train_rows": int(len(y_train)), "test_rows": int(len(y_test)),
        "dataset_note": "768 records from women aged 21+ of Pima heritage; not representative of the general population.",
    }

def predict_probability(bundle: dict[str, Any], values: dict[str, float | None]) -> float:
    missing = set(FEATURES).difference(values)
    if missing:
        raise ValueError(f"Missing model inputs: {sorted(missing)}")
    row = pd.DataFrame([{key: values[key] for key in FEATURES}], columns=FEATURES)
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    return min(1.0, max(0.0, probability))

def recommendations(band: str, language: str = "en") -> list[dict[str, str]]:
    text = {
      "en": {
        "low": [("Keep balanced habits","Choose varied meals and water instead of sugary drinks most often."),("Stay active","Build regular, age- and ability-appropriate movement into your week."),("Keep routine checkups","Follow a healthcare professional's advice about screening.")],
        "moderate": [("Review the result","Discuss the result with a healthcare professional; ask whether HbA1c or repeat glucose testing is appropriate."),("Improve everyday choices","Limit sugary drinks and choose fibre-rich foods more often."),("Move regularly","Choose safe activities you enjoy and build consistency gradually."),("Track health information","Keep previous test results and discuss family history with your clinician.")],
        "high": [("Arrange a medical review","Contact a qualified healthcare professional to discuss confirmatory testing such as HbA1c or laboratory glucose testing."),("Do not self-diagnose","This educational model cannot confirm diabetes. Do not start, stop, or change medication based on this result."),("Ask for an individual plan","A clinician can help choose food, activity, and follow-up steps that fit your circumstances."),("Seek urgent care for severe symptoms","If you feel acutely unwell or have severe symptoms, seek urgent medical care.")],
      },
      "ar": {
        "low": [("حافظ على العادات المتوازنة","اختر وجبات متنوعة ومتوازنة، واجعل الماء بديلًا للمشروبات المحلاة غالبًا."),("حافظ على النشاط","اجعل الحركة المنتظمة المناسبة لعمرك وقدرتك جزءًا من الأسبوع."),("تابع الفحوصات الدورية","اتبع إرشادات مختص الرعاية الصحية بشأن الفحوصات.")],
        "moderate": [("راجع النتيجة","ناقش النتيجة مع مختص صحي واسأله عن ملاءمة تحليل HbA1c أو إعادة تحليل الجلوكوز."),("حسّن الاختيارات اليومية","قلل المشروبات المحلاة واختر الأطعمة الغنية بالألياف بشكل متكرر."),("مارس الحركة بانتظام","اختر نشاطًا آمنًا تستمتع به وزد الانتظام تدريجيًا."),("تابع معلوماتك الصحية","احتفظ بنتائج الفحوصات السابقة وناقش التاريخ العائلي مع الطبيب.")],
        "high": [("رتّب مراجعة طبية","تواصل مع مختص صحي لمناقشة الفحوصات التأكيدية مثل HbA1c أو تحليل الجلوكوز المعملي."),("لا تعتمد على التطبيق للتشخيص","هذا النموذج تعليمي ولا يؤكد الإصابة. لا تبدأ دواءً أو توقفه أو تغيّره بناءً على النتيجة."),("اطلب خطة مناسبة لحالتك","يمكن للطبيب مساعدتك في اختيار خطوات التغذية والنشاط والمتابعة المناسبة."),("اطلب المساعدة العاجلة عند الأعراض الشديدة","إذا شعرت بتوعك حاد أو أعراض شديدة، اطلب الرعاية الطبية العاجلة.")],
      },
    }
    if band not in {"low","moderate","high"} or language not in text:
        raise ValueError("Unknown recommendation band or language.")
    return [{"title": title, "message": message} for title, message in text[language][band]]
