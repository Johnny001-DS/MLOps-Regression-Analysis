# MLOps Regression Analysis

## Author

Karan Badlani

## Purpose

Build and ship an end-to-end machine learning regression system for housing price prediction. The project moves beyond notebook experimentation by organizing the workflow into production-style feature, training, tuning, evaluation, inference, batch, API, dashboard, Docker, and CI layers.

The model predicts housing prices using engineered time, location, market, and encoded categorical features. The project is structured to support repeatable local development, testable ML pipelines, containerized serving, and cloud deployment patterns.

## Problem Solved and Benefits

Housing price prediction is useful for real estate analytics, market monitoring, investment research, and internal pricing tools. A reliable regression workflow needs more than a trained model: it needs consistent preprocessing, leakage-safe feature engineering, reproducible training, serving-time schema alignment, and automated validation.

This project helps solve that problem by:

- Splitting data by time instead of random sampling to better reflect real forecasting conditions.
- Cleaning and standardizing housing market records before modeling.
- Applying frequency and target encoding without leaking evaluation data into training.
- Training XGBoost regression models for tabular housing-price prediction.
- Supporting hyperparameter tuning with Optuna and experiment tracking with MLflow.
- Providing both a FastAPI prediction service and a Streamlit dashboard.
- Packaging services with Docker.
- Running a GitHub Actions CI pipeline that installs dependencies, runs tests, and builds Docker images.

## What I Built

- Data loading pipeline: Reads raw housing data, sorts by date, and creates train/eval/holdout splits.
- Preprocessing pipeline: Normalizes city names, optionally merges metro latitude/longitude data, removes duplicates, and filters extreme outliers.
- Feature engineering pipeline: Adds date features, frequency-encodes `zipcode`, target-encodes `city_full`, drops leakage-prone columns, and saves reusable encoders.
- Training pipeline: Trains an XGBoost regressor and reports MAE, RMSE, and R2.
- Tuning pipeline: Uses Optuna to search XGBoost hyperparameters while logging trials to MLflow.
- Evaluation pipeline: Loads a saved model and evaluates it against the evaluation split.
- Inference pipeline: Applies serving-time transformations, aligns input features to the training schema, and returns predictions.
- Batch pipeline: Runs monthly predictions on holdout data and writes prediction CSV files.
- API service: Exposes health, prediction, batch, and latest-prediction endpoints through FastAPI.
- Dashboard: Provides a Streamlit holdout explorer with filters, metrics, and prediction-vs-actual charts.
- Containerization: Includes separate Dockerfiles for the FastAPI service and the Streamlit dashboard.
- CI pipeline: Uses GitHub Actions to run tests and build both Docker images.

## Project Architecture

```mermaid
flowchart LR
    A["Raw Housing CSV"] --> B["Time-Based Split"]
    B --> C["Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["Train/Eval/Holdout Features"]
    E --> F["XGBoost Training"]
    F --> G["Model Evaluation"]
    F --> H["MLflow Tracking"]
    F --> I["Saved Model Artifacts"]
    D --> J["Saved Encoders"]
    I --> K["Inference Pipeline"]
    J --> K
    K --> L["FastAPI Prediction Service"]
    K --> M["Monthly Batch Predictions"]
    L --> N["Streamlit Dashboard"]
    L --> O["Docker API Image"]
    N --> P["Docker Streamlit Image"]
    O --> Q["GitHub Actions CI"]
    P --> Q
```

## Repository Structure

```text
.
|-- README.md
|-- Dockerfile
|-- Dockerfile.streamlit
|-- pyproject.toml
|-- uv.lock
|-- pytest.ini
|-- app.py
|-- CLAUDE.md
|-- configs/
|   |-- app_config.yml
|   |-- ge_expectations.yml
|   `-- mlflow_config.yml
|-- models/
|   |-- freq_encoder.pkl
|   |-- target_encoder.pkl
|   |-- xgb_best_model.pkl
|   `-- xgb_model.pkl
|-- notebooks/
|   |-- 00_data_split.ipynb
|   |-- 01_EDA_cleaning.ipynb
|   |-- 02_feature_eng_encoding.ipynb
|   |-- 03_baseline.ipynb
|   |-- 04_linear_regression_regularization.ipynb
|   |-- 05_XGBoost.ipynb
|   |-- 06_hyperparameter_tuning_MFLow.ipynb
|   `-- 07_S3_push_datasets_AWS.ipynb
|-- src/
|   |-- api/
|   |   `-- main.py
|   |-- batch/
|   |   `-- run_monthly.py
|   |-- feature_pipeline/
|   |   |-- load.py
|   |   |-- preprocess.py
|   |   `-- feature_engineering.py
|   |-- inference_pipeline/
|   |   `-- inference.py
|   `-- training_pipeline/
|       |-- train.py
|       |-- tune.py
|       `-- eval.py
|-- tests/
|   |-- conftest.py
|   |-- data_quality.py
|   |-- test_features.py
|   |-- test_inference.py
|   `-- test_training.py
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- housing-api-task-def.json
`-- streamlit-task-def.json
```

## Dataset

The project is designed for time-stamped housing market data. The raw dataset is expected to contain columns such as:

- `date`
- `price`
- `zipcode`
- `city_full`
- `median_list_price`
- Additional market and location attributes used during feature engineering and modeling.

The pipeline expects data in paths such as:

```text
data/raw/untouched_raw_original.csv
data/raw/train.csv
data/raw/eval.csv
data/raw/holdout.csv
data/processed/feature_engineered_train.csv
data/processed/feature_engineered_eval.csv
data/processed/feature_engineered_holdout.csv
```

The `data/` directory is intentionally ignored by git because real datasets can be large or private. For CI, the test suite generates small deterministic synthetic data so the repository can validate successfully without committing raw data.

## Methodology

### 1. Data Loading and Time-Based Splitting

`src/feature_pipeline/load.py` loads the raw housing CSV, converts `date` to datetime, sorts records chronologically, and creates three time-based splits:

| Split | Date Rule | Purpose |
| --- | --- | --- |
| Train | Before 2020-01-01 | Model fitting |
| Eval | 2020-01-01 to before 2022-01-01 | Validation and tuning |
| Holdout | 2022-01-01 and later | Future-style inference and dashboard analysis |

This split strategy avoids random leakage across time and better matches how housing prediction would work in a real forecasting setting.

### 2. Preprocessing

`src/feature_pipeline/preprocess.py` prepares each split before modeling.

Main preprocessing steps:

- Normalizes city names by lowercasing, trimming, and standardizing dash characters.
- Applies manual city-name mappings for known metro naming differences.
- Optionally merges latitude and longitude from a metro lookup file.
- Skips the city merge gracefully when `city_full` or the metro file is unavailable.
- Drops duplicate rows while preserving date/year differences.
- Removes extreme outliers where `median_list_price` is above 19 million.

### 3. Feature Engineering

`src/feature_pipeline/feature_engineering.py` converts cleaned splits into model-ready tabular features.

Feature engineering includes:

- Date features: `year`, `quarter`, and `month`.
- Frequency encoding: `zipcode` is converted into `zipcode_freq` using counts from the training split.
- Target encoding: `city_full` is converted into `city_full_encoded` using only training data.
- Leakage prevention: raw fields such as `date`, `city_full`, `zipcode`, and `median_sale_price` are dropped before model training.
- Encoder persistence: frequency and target encoders are saved in `models/`.

The implementation uses train-only fitting for encoders, then applies those encoders to eval and holdout data. This helps prevent target leakage and keeps inference consistent with training.

### 4. Model Training

`src/training_pipeline/train.py` trains an `XGBRegressor`.

Default model behavior:

- Target column: `price`
- Model: XGBoost regressor
- Metrics: MAE, RMSE, R2
- Tree method: `hist`
- Saved artifact: `models/xgb_model.pkl`

The training function accepts custom model parameters, sampling fractions, random state values, and output paths. This makes it usable both for production runs and fast CI tests.

### 5. Hyperparameter Tuning

`src/training_pipeline/tune.py` uses Optuna to tune XGBoost hyperparameters.

Search space includes:

- `n_estimators`
- `max_depth`
- `learning_rate`
- `subsample`
- `colsample_bytree`
- `min_child_weight`
- `gamma`
- `reg_alpha`
- `reg_lambda`

Each trial logs parameters and metrics to MLflow. The best model is retrained and saved to `models/xgb_best_model.pkl`.

### 6. Evaluation

`src/training_pipeline/eval.py` loads a saved model and calculates:

- Mean Absolute Error
- Root Mean Squared Error
- R2 score

These metrics provide both absolute-error and variance-explained views of model quality.

### 7. Inference

`src/inference_pipeline/inference.py` handles serving-time prediction.

Inference workflow:

1. Accept a raw or feature-engineered input DataFrame.
2. Apply preprocessing helpers.
3. Add date features when a `date` column exists.
4. Load saved frequency and target encoders when applicable.
5. Drop leakage columns.
6. Separate actual `price` values when present.
7. Reindex input columns to match the training feature schema.
8. Load the saved model.
9. Return predictions in a `predicted_price` column.

This feature-schema alignment is one of the most important production safeguards in the project.

### 8. API Service

`src/api/main.py` exposes the model through FastAPI.

Endpoints:

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Basic service check |
| `/health` | `GET` | Checks model availability and expected feature count |
| `/predict` | `POST` | Runs batch predictions from JSON records |
| `/run_batch` | `POST` | Triggers monthly holdout batch predictions |
| `/latest_predictions` | `GET` | Returns a preview of the latest prediction file |

The API is designed to download model and feature artifacts from S3 when they are not already cached locally.

### 9. Streamlit Dashboard

`app.py` provides an interactive dashboard for reviewing holdout predictions.

Dashboard capabilities:

- Select year, month, and region.
- Send selected records to the FastAPI prediction endpoint.
- Display predictions against actual prices.
- Compute MAE, RMSE, and average percentage error.
- Plot monthly actual-vs-predicted trend lines.

## Model Artifacts

The repository includes trained model and encoder artifacts under `models/`:

| Artifact | Purpose |
| --- | --- |
| `xgb_model.pkl` | Baseline XGBoost model |
| `xgb_best_model.pkl` | Tuned/best XGBoost model |
| `freq_encoder.pkl` | Frequency map for zipcode encoding |
| `target_encoder.pkl` | Target encoder for city-level encoding |

These artifacts support local inference and containerized serving. In a production setup, the same artifacts can be stored and versioned in S3.

## Data Leakage Prevention

The project includes several leakage-prevention patterns:

- Time-based split instead of random split.
- Encoders are fitted only on the training split.
- Evaluation and holdout data are transformed using training-derived encoders.
- Leakage-prone columns are dropped before training.
- Inference reindexes inputs to the training feature schema.

## CI Pipeline

The GitHub Actions workflow is defined in `.github/workflows/ci.yml`.

The CI pipeline runs on pushes to `main` and on pull requests.

CI steps:

1. Check out the repository.
2. Set up Python 3.11.
3. Install `uv`.
4. Install Python dependencies with `uv sync --frozen`.
5. Run the pytest suite.
6. Build the FastAPI Docker image.
7. Build the Streamlit Docker image.

The tests generate small synthetic data in `tests/conftest.py`, which allows CI to pass without committing private or large housing datasets.

## Docker

The project includes separate containers for the API and dashboard.

Build the FastAPI container:

```bash
docker build -t mlops-regression-api -f Dockerfile .
```

Run the FastAPI container:

```bash
docker run -p 8000:8000 mlops-regression-api
```

Build the Streamlit container:

```bash
docker build -t mlops-regression-streamlit -f Dockerfile.streamlit .
```

Run the Streamlit container:

```bash
docker run -p 8501:8501 mlops-regression-streamlit
```

## Local Setup

Install dependencies:

```bash
uv sync
```

Run tests:

```bash
uv run pytest
```

Run the data pipeline:

```bash
uv run python src/feature_pipeline/load.py
uv run python -m src.feature_pipeline.preprocess
uv run python -m src.feature_pipeline.feature_engineering
```

Train and evaluate:

```bash
uv run python src/training_pipeline/train.py
uv run python src/training_pipeline/eval.py
```

Tune with Optuna and MLflow:

```bash
uv run python src/training_pipeline/tune.py
```

Run the API:

```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Run the dashboard:

```bash
uv run streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

## AWS Deployment Design

The project includes ECS task definition files:

- `housing-api-task-def.json`
- `streamlit-task-def.json`

The intended cloud architecture is:

- S3 for datasets and model artifacts.
- ECR for Docker images.
- ECS Fargate for API and dashboard containers.
- Application Load Balancer for routing public traffic.
- Environment variables for AWS region, S3 bucket, and API URL.

The new CI workflow focuses on testing and Docker builds. Deployment can be added later as a separate workflow that requires AWS secrets.

## Tools and Libraries

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Category Encoders
- Optuna
- MLflow
- FastAPI
- Streamlit
- Plotly
- Boto3
- Great Expectations
- Evidently
- Docker
- GitHub Actions
- uv

## Future Improvements

- Add a small public sample dataset for local demos.
- Add API tests with FastAPI `TestClient`.
- Add model-card documentation for the saved XGBoost model.
- Add drift monitoring with Evidently reports.
- Add Great Expectations checks to CI for generated or sample datasets.
- Add a separate CD workflow for AWS ECR/ECS deployment.
- Add Docker Compose for running the API and Streamlit dashboard together.
- Add a `/metrics` endpoint for production monitoring.

## Conclusion

MLOps Regression Analysis demonstrates how a housing-price regression model can be structured as a production-minded ML system. It includes modular pipelines, leakage-safe feature engineering, XGBoost training and tuning, MLflow tracking, inference schema alignment, FastAPI serving, Streamlit visualization, Docker packaging, and a working GitHub Actions CI workflow.

The result is a practical MLOps regression project that can be tested, containerized, extended, and deployed with a clear path from raw data to model serving.
