# credit_risk_platform

A production-style credit risk analytics platform for model training, explainable predictions, and natural-language SQL exploration of Home Credit applicant data.

## Architecture

```text
Data -> Preprocessor -> LightGBM -> SHAP -> Streamlit UI
                                         \-> NL->SQL -> Gemini API -> UI
```

## Setup

1. Clone the repository.
2. Add the Kaggle CSV files to `data/`:
   - `application_train.csv`
   - `application_test.csv`
   - `bureau.csv`
   - `bureau_balance.csv`
   - `previous_application.csv`
3. Copy `.env.example` to `.env` and add your `gemini_API_KEY`.
4. Build and start the app with Docker:

```bash
docker compose up --build -d
```

5. Open the app in your browser:

```text
http://localhost:8501
```

## Docker Deployment

The project is ready to run as a Docker deployment with the compose file in the repository root.

```bash
docker compose up --build -d
```

This will:
- Build the Streamlit application image.
- Mount `data/` into `/app/data` and `models/` into `/app/models`.
- Load environment variables from `.env`.
- Expose the app on port `8501`.

To view logs:

```bash
docker compose logs -f
```

To stop the deployment:

```bash
docker compose down
```

## Project Overview

This project combines classical credit risk modeling with an interactive Streamlit application:
- `src/data/loader.py` loads and merges Home Credit tables.
- `src/data/preprocessor.py` cleans, encodes, imputes, and persists preprocessing artifacts.
- `src/ml/train.py` trains a LightGBM model and a LogisticRegression baseline, then saves artifacts.
- `src/ml/predict.py` serves predictions and SHAP explanations for UI inputs.
- `src/talk_to_data/` powers natural-language questions over a SQLite `applicants` table using Gemini.
- `app.py` is the Streamlit dashboard for EDA, prediction, explainability, metrics, and chat.

## Model Selection Rationale

### Why LightGBM
LightGBM is a strong fit for tabular credit risk data because it:
- Handles nonlinear relationships and feature interactions well.
- Performs strongly on mixed numeric and categorical feature sets after encoding.
- Trains efficiently on large tabular datasets.
- Produces feature importances that are easy to interpret in the UI.

### Why SMOTE
The Home Credit target is imbalanced, with far fewer defaults than non-defaults. SMOTE helps by:
- Synthesizing minority-class training examples instead of simply duplicating rows.
- Improving the model's exposure to default cases during training.
- Reducing the risk that the model learns a majority-class-only decision boundary.

SMOTE is applied only to the training split to avoid leaking synthetic information into evaluation data.

## Evaluation Results

The training pipeline writes metrics to `models/metrics.json` after a run. Use the latest trained values from that file or the Streamlit Model Metrics tab.

| Metric | Value |
| --- | --- |
| ROC-AUC | Available after running training |
| PR-AUC | Available after running training |
| F1 | Available after running training |

## NL->SQL Prompt Engineering

The `SYSTEM_PROMPT` in `src/talk_to_data/prompt_templates.py` is designed to keep SQL generation narrow, safe, and business-oriented:
- It frames Gemini as a SQL expert for the credit risk database.
- It enumerates all schema columns with short descriptions.
- It forces the model to return only valid SQLite SQL, with no explanation or markdown.
- It requires `LIMIT 1000` to avoid large result sets.
- It includes five example natural-language to SQL pairs so the model can imitate the expected style and level of detail.

A hallucination guard in `TalkToData` validates that generated SQL only uses columns defined in the schema before the query is executed.

## Example Chatbot Questions and Answers

1. Question: How many applicants defaulted?
   Answer: The query counts records where `TARGET = 1`, giving the total number of defaults.

2. Question: What is the average income of high risk applicants?
   Answer: The query averages `AMT_INCOME_TOTAL` for applicants where `TARGET = 1`.

3. Question: Show default rate by gender.
   Answer: The query groups by `CODE_GENDER` and calculates the average of `TARGET` to estimate default rate by gender.

4. Question: Top 10 applicants with highest credit amount who defaulted.
   Answer: The query filters on `TARGET = 1`, sorts by `AMT_CREDIT` descending, and returns the top 10 applicants.

5. Question: What percentage of applicants have external source score above 0.7?
   Answer: The query checks `EXT_SOURCE_1`, `EXT_SOURCE_2`, and `EXT_SOURCE_3` and returns the share of applicants with at least one score above 0.7.

## Known Limitations

- The app expects the Kaggle Home Credit CSV files to be present in `data/`.
- Prediction and explainability require trained artifacts in `models/`.
- The current talk-to-data flow depends on a valid Gemini API key and network access.
- SHAP waterfall plots are generated from the trained LightGBM model and may be slow on large inputs.
- The SQLite schema includes only the 30 most important columns, so some questions about the full dataset may not be answerable.

## Future Improvements

- Expand the SQLite schema to support more Home Credit tables and richer analyses.
- Add automated training and evaluation commands to the Docker image or CI pipeline.
- Add user authentication and role-based access controls.
- Persist chat history and prediction history for auditability.
- Add model calibration and threshold tuning for business-specific decisioning.
- Support batch scoring and downloadable scorecards.

## Folder Structure

```text
credit_risk_platform/
├── data/                  Raw Kaggle CSV inputs
├── documents/             Final project PDF and supporting documents
├── notebooks/             EDA notebook and exported script
│   ├── eda.ipynb
│   └── eda.py
├── src/                   Core application and ML code
│   ├── data/              Loading and preprocessing logic
│   ├── ml/                Training, evaluation, and prediction service
│   ├── talk_to_data/      Natural-language-to-SQL service
│   └── utils/             Logging, config, and helper utilities
├── sql/                   SQLite schema for the applicants table
├── models/                Saved model artifacts, metrics, and plots
├── app.py                 Streamlit application entrypoint
├── Dockerfile             Container image definition
├── docker-compose.yml     Local development and deployment composition
├── requirements.txt       Python dependencies
├── .env.example           Environment variable template
└── README.md              Project documentation
```

## Running Locally Without Docker

If you prefer to run directly in Python after installing dependencies:

```bash
streamlit run app.py
```

Make sure `data/` and `models/` contain the expected files before starting the app.
