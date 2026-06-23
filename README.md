<div align="center">

# Credit Score Prediction Model

**A production-style credit default risk scoring API** — LightGBM-based triage system that classifies loan applicants into Approve, Reject, or Manual Review.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

[Demo](#demo) · [Features](#features) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](#contribution)

</div>

---

<details>
<summary><strong>Table of Contents</strong></summary>

1. [Introduction](#introduction)
2. [Demo](#demo)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Working](#working)
6. [Tech Stack](#tech-stack)
7. [Project Structure](#project-structure)
8. [Quick Start](#quick-start)
9. [Contribution](#contribution)
10. [Contact](#contact)
11. [License](#license)

</details>

---

## Introduction

The Credit Score Prediction Model is a machine learning service that predicts an individual's probability of serious credit delinquency from financial and demographic attributes, and converts that probability into an automated lending decision.

Rather than returning a raw score, the system implements a **dual-threshold triage policy**: applicants are automatically **approved** or **rejected** when the model is confident, and routed to **manual review** when the prediction falls in an ambiguous middle band. On held-out test data, this policy auto-decides **77.6%** of applications with **92.5% accuracy** on those auto-decided cases, while the remaining ambiguous cases are deferred for human review — a pattern commonly used in real-world underwriting systems to control false approvals/rejections.

The project covers the full ML lifecycle: data preprocessing and feature engineering, model training with class-imbalance handling, and a Dockerized FastAPI service for real-time inference.

## Demo

> Add a screenshot of the Swagger UI (`/docs`) or a short screen recording of a sample request here.

<div align="center">

| Swagger UI (`/docs`) |
|:---:|
| ![Swagger UI](docs/assets/swagger-ui.png) |

</div>

**Example request**

```bash
curl -X POST "http://127.0.0.1:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
        "age": 45,
        "MonthlyIncome": 5400,
        "DebtRatio": 0.32,
        "RevolvingUtilizationOfUnsecuredLines": 0.45,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfDependents": 2
      }'
```

**Example response**

```json
{
  "probability_default": 0.0821,
  "decision": 0,
  "decision_label": "APPROVE",
  "low_risk_threshold": 0.25,
  "high_risk_threshold": 0.75,
  "model_features": 19,
  "top_features": [
    { "feature": "RevolvingUtilizationOfUnsecuredLines", "importance": 412.0 },
    { "feature": "num_delinquencies", "importance": 388.0 },
    { "feature": "DebtRatio", "importance": 301.0 },
    { "feature": "MonthlyIncome_log", "importance": 274.0 },
    { "feature": "age_risk", "importance": 190.0 }
  ]
}
```

## Features

- **Engineered risk features** — Income transformations (log, missing-value flags), aggregated delinquency counts, debt-to-income ratio, utilization-by-account interaction, and age-risk buckets, computed identically at training and inference time.
- **Class-imbalance-aware training** — LightGBM trained with a tuned `scale_pos_weight` to handle the heavy class imbalance typical of default-prediction datasets (~5% positive rate).
- **Dual-threshold triage** — Predictions are mapped to `APPROVE`, `REJECT`, or `MANUAL_REVIEW` using configurable low/high risk thresholds instead of a single binary cutoff.
- **Built-in explainability** — Every response includes the top 5 features driving that specific prediction.
- **Dockerized inference service** — A self-contained FastAPI microservice with all native dependencies (LightGBM build tools) handled in the image.
- **Reproducible training pipeline** — The full data-to-artifact workflow is captured in a single, re-runnable notebook.

## Architecture

The project separates **offline training** (notebook → serialized pipeline) from **online inference** (FastAPI → triage decision), with both sides sharing identical feature engineering logic to guarantee train/serve parity.

```mermaid
flowchart LR
    subgraph Offline Training
        DATA["credit_data.csv"] --> FE1["Feature Engineering"]
        FE1 --> TRAIN["LightGBM Training<br/>class-imbalance handling"]
        TRAIN --> ART[("model.pkl<br/>pipeline + feature list")]
    end

    subgraph Online Inference - FastAPI
        CLIENT["Client"] -->|POST /score| API["app.py"]
        API --> FE2["Feature Engineering<br/>(mirrors training)"]
        FE2 --> ART
        ART --> PRED["predict_proba"]
        PRED --> TRIAGE["Triage Decision<br/>Approve / Review / Reject"]
        TRIAGE --> CLIENT
    end
```

| Component | Responsibility |
|---|---|
| `src/Training Pipeline/` | EDA, feature engineering, LightGBM training, threshold evaluation, artifact serialization |
| `model/` | Serialized pipeline artifact (preprocessing + LightGBM model + feature list) loaded at API startup |
| `src/app.py` | FastAPI service — input validation, feature engineering, inference, triage logic, explainability |

## Working

1. **Load** — The training notebook loads the source dataset (150,000 records) and drops rows with a missing target.
2. **Engineer** — Raw fields are transformed into 19 model features: income log-transform and missing flags, aggregated delinquency counts, a severe-delinquency flag, a high-debt-ratio flag, utilization × open-accounts interaction, delinquency-per-account, debt-to-income, credit-per-account, and an age-risk bucket.
3. **Train** — A LightGBM classifier is trained inside a scikit-learn `Pipeline` (median imputation + model), with `scale_pos_weight` tuned to counteract class imbalance.
4. **Evaluate & Triage** — Predicted probabilities are split into three bands using the low (0.25) and high (0.75) risk thresholds; performance is measured only on the auto-decided subset to reflect real-world usage.
5. **Serialize** — The fitted pipeline, feature list, and threshold configuration are saved as a single artifact via `joblib`.
6. **Serve** — The FastAPI app loads that artifact at startup. Each request is feature-engineered with the same logic, scored, mapped to a decision label, and returned with its top contributing features.

## Tech Stack

<table>
<tr>
<td><strong>API Service</strong></td>
<td>
<img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Uvicorn-2A2A2A?style=flat-square" />
<img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" />
</td>
</tr>
<tr>
<td><strong>Modeling</strong></td>
<td>
<img src="https://img.shields.io/badge/LightGBM-9ACD32?style=flat-square" />
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" />
<img src="https://img.shields.io/badge/joblib-4051B5?style=flat-square" />
</td>
</tr>
<tr>
<td><strong>Data Processing</strong></td>
<td>
<img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
</td>
</tr>
<tr>
<td><strong>EDA & Training</strong></td>
<td>
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" />
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" />
<img src="https://img.shields.io/badge/Seaborn-3776AB?style=flat-square" />
</td>
</tr>
<tr>
<td><strong>Deployment</strong></td>
<td>
<img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
</td>
</tr>
</table>

## Project Structure

```
Credit_Score_Prediction_Model/
├── data/                    # Source dataset (credit_data.csv)
├── model/                   # Serialized LightGBM pipeline artifacts (joblib)
├── src/
│   ├── app.py                    # FastAPI inference service
│   └── Training Pipeline/        # Notebook: EDA, feature engineering, model training
├── Dockerfile                # Container build for the inference API
├── requirements.txt
└── README.md
```

> Note: a trained model artifact is already committed under `model/`, so the API can run out of the box without retraining.

## Quick Start

### Prerequisites

- [Python](https://www.python.org/) 3.10+ (matches the Docker base image)
- [Git](https://git-scm.com/)
- [Docker](https://www.docker.com/) (optional, for containerized deployment)

### Environment

No environment variables or `.env` file are required — the API resolves the model path relative to its own location and runs with sensible defaults out of the box.

### Installation

```bash
git clone https://github.com/DevSharma03/Credit_Score_Prediction_Model.git
cd Credit_Score_Prediction_Model

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Running

<details>
<summary><strong>Run locally with Uvicorn</strong></summary>

```bash
uvicorn src.app:app --reload --port 8000
```

- API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

</details>

<details>
<summary><strong>Run with Docker</strong></summary>

```bash
docker build -t credit-score-api .
docker run -p 8000:8000 credit-score-api
```

- API: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`

</details>

<details>
<summary><strong>Retrain the model (optional)</strong></summary>

Open and run all cells in:

```
src/Training Pipeline/credit_analysis_pipeline.ipynb
```

This regenerates the serialized pipeline artifact from `data/credit_data.csv`.

</details>

## Contribution

Contributions are welcome.

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Make your changes, keeping feature engineering in `app.py` consistent with the training notebook.
3. Commit using a clear, descriptive message:
   ```bash
   git commit -m "feat: add your feature"
   ```
4. Push your branch and open a pull request against `main`, describing the change and its motivation.

Please open an [issue](https://github.com/DevSharma03/Credit_Score_Prediction_Model/issues) for bugs or feature requests before submitting large changes.

## Contact

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-DevSharma03-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/DevSharma03)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-devsharma09-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/devsharma09)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit_Site-000000?style=flat-square&logo=vercel&logoColor=white)](https://dev-portfolio-lyart-six.vercel.app/)
[![Email](https://img.shields.io/badge/Email-Contact-D14836?style=flat-square&logo=gmail&logoColor=white)](mailto:work.devashishsharma09@gmail.com)

</div>

| Channel | Link |
|---|---|
| Issues | [Report a bug](https://github.com/DevSharma03/Credit_Score_Prediction_Model/issues) |

## License

No `LICENSE` file is currently included in this repository. Add one (for example, the [MIT License](https://choosealicense.com/licenses/mit/)) to clarify the terms under which others can use, modify, or distribute this code.

<div align="center">

Built by [Devashish Sharma](https://github.com/DevSharma03)

</div>
