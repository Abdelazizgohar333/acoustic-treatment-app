import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path
import joblib

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# 1. قراءة الداتا
df = pd.read_csv("rooms_acoustic_treatment_dataset.csv")


from generate import CATEGORICAL_FEATURES as categorical_features
from generate import NUMERIC_FEATURES as numeric_features
from generate import build_features

targets = [
    "absorptive_panels_m2",
    "ceiling_clouds_m2",
    "acoustic_curtains_m2",
    "bass_traps_units",
    "diffusers_m2",
]

# الموديل بياخد وصف الأوضة + الـ RT60 المقاس + كميات فيزيائية (شوف build_features في generate.py)
X = build_features(df)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

results = []
sample_preds = {}

for target in targets:
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.08,
                    max_depth=5,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_DIR / f"{target}.joblib")  # للـ Streamlit app
    pred = np.clip(model.predict(X_test), 0.0, None)

    if target == "bass_traps_units":
        pred_eval = np.rint(pred)
    else:
        pred_eval = np.round(pred, 2)

    mae = mean_absolute_error(y_test, pred_eval)
    r2 = r2_score(y_test, pred_eval)

    results.append(
        {
            "target": target,
            "actual_mean": round(float(y_test.mean()), 2),
            "pred_mean": round(float(pred_eval.mean()), 2),
            "mae": round(float(mae), 2),
            "r2": round(float(r2), 4),
        }
    )

    sample_preds[f"{target}_actual"] = y_test.iloc[:5].values
    sample_preds[f"{target}_pred"] = pred_eval[:5]

summary_df = pd.DataFrame(results)
print("=== Multi-Target Model Evaluation Summary ===")
print(summary_df.to_string(index=False))

summary_df.to_csv("treatment_models_evaluation.csv", index=False)
print("\nSaved evaluation summary to treatment_models_evaluation.csv")

sample_df = pd.DataFrame(sample_preds)
print("\n=== First 5 Test Rooms Predictions ===")
print(sample_df.T.to_string())