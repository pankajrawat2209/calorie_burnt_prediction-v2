from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    calories_path = base_dir / "data" / "calories.csv"
    model_output_path = base_dir / "models" / "finalized_model.pkl"

    df = load_dataset(str(calories_path))

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_cols = ["Gender"]
    numeric_cols = [col for col in FEATURE_COLUMNS if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=50,      # changed from 150
                    max_depth=15,         # added to cap tree size
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"Loaded {len(df)} rows from {calories_path.name}")
    print(f"Model Evaluation -> MAE: {mae:.2f} kcal | R² Score: {r2:.4f}")

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_pipeline, model_output_path, compress=3)  # added compress=3
    print(f"Saved trained pipeline to: {model_output_path}")


if __name__ == "__main__":
    main()