from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from joblib import dump
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CI_MODEL_PATH = PROCESSED_DIR / "ci_xgb_best_model.pkl"


def _make_feature_frame(n_rows: int, seed: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_rows, freq="MS")
    year = dates.year
    month = dates.month
    quarter = dates.quarter
    zipcode_freq = rng.integers(2, 40, size=n_rows)
    city_full_encoded = rng.normal(450_000, 80_000, size=n_rows)
    median_list_price = rng.normal(500_000, 120_000, size=n_rows)
    homes_sold = rng.integers(5, 500, size=n_rows)
    pending_sales = rng.integers(1, 400, size=n_rows)
    median_dom = rng.integers(5, 180, size=n_rows)
    avg_sale_to_list = rng.normal(0.98, 0.05, size=n_rows)
    lat = rng.normal(37.5, 4.0, size=n_rows)
    lng = rng.normal(-95.0, 8.0, size=n_rows)

    price = (
        median_list_price * 0.72
        + city_full_encoded * 0.20
        + homes_sold * 125
        - median_dom * 450
        + zipcode_freq * 850
        + (year - 2018) * 4_000
        + rng.normal(0, 15_000, size=n_rows)
    )

    return pd.DataFrame(
        {
            "year": year,
            "quarter": quarter,
            "month": month,
            "median_list_price": median_list_price,
            "homes_sold": homes_sold,
            "pending_sales": pending_sales,
            "median_dom": median_dom,
            "avg_sale_to_list": avg_sale_to_list,
            "lat": lat,
            "lng": lng,
            "zipcode_freq": zipcode_freq,
            "city_full_encoded": city_full_encoded,
            "price": price,
        }
    )


def pytest_sessionstart(session):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train = _make_feature_frame(n_rows=240, seed=42, start="2018-01-01")
    eval_df = _make_feature_frame(n_rows=160, seed=123, start="2020-01-01")

    train_path = PROCESSED_DIR / "feature_engineered_train.csv"
    eval_path = PROCESSED_DIR / "feature_engineered_eval.csv"
    train.to_csv(train_path, index=False)
    eval_df.to_csv(eval_path, index=False)

    X_train = train.drop(columns=["price"])
    y_train = train["price"]
    model = XGBRegressor(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
    )
    model.fit(X_train, y_train)
    dump(model, CI_MODEL_PATH)


@pytest.fixture(scope="session")
def ci_model_path() -> Path:
    return CI_MODEL_PATH
