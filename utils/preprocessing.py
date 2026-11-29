from pathlib import Path
import pandas as pd
from pandas.errors import EmptyDataError

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]
TARGET_COLUMN = "Calories"

COLUMN_RENAME_MAP = {
    "User_Id": "User_ID",
    "user_id": "User_ID",
    "Heart_rate": "Heart_Rate",
    "heart_rate": "Heart_Rate",
    "Body_temp": "Body_Temp",
    "body_temp": "Body_Temp",
}


def load_dataset(calories_path: str) -> pd.DataFrame:
    """Load calories.csv, normalize column names, validate schema, and clean rows."""
    path = Path(calories_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty (0 bytes): {path}")

    try:
        df = pd.read_csv(path)
    except EmptyDataError as exc:
        raise ValueError(f"No columns or data could be parsed from: {path}") from exc

    df.columns = [col.strip() for col in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_RENAME_MAP.items() if k in df.columns})

    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {path}: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.drop_duplicates().dropna(subset=required_cols).reset_index(drop=True)
    return df