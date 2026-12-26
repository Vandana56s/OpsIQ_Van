# OpsIQ — Agentic AI Business Intelligence & Decision Support Platform

An end-to-end, locally hosted AI-powered business intelligence platform that combines data analytics, machine learning, retrieval-augmented generation and agentic workflows to support business decision-making.

OpsIQ enables users to query business data using natural language, generate demand forecasts, investigate performance changes and retrieve evidence-based answers from business knowledge documents.

**Developed by Vandana Sharma**

## Project Highlights

| Metric                                  |              Result |
| --------------------------------------- | ------------------: |
| Automated tests passed                  |             527/527 |
| Historical orders analyzed              |              99,441 |
| Source datasets                         |                   9 |
| Historical GMV                          |     R$13.22 million |
| RAG development benchmark accuracy      |               87.5% |
| Unsupported RAG question rejection      |               12/12 |
| Prompt injection benchmark rejection    |                 4/4 |
| SQL demonstration accuracy              |                 5/5 |
| Average predefined KPI response latency | Approximately 95 ms |
| Paid LLM API dependency                 |                None |

## Application Screenshots

### Business Dashboard

![Business Dashboard](docs/screenshots/dashboard.png)

### AI Business Assistant

![AI Assistant](docs/screenshots/assistant.png)

### Demand Forecasting

![Demand Forecasting](docs/screenshots/forecasting.png)

### Root Cause Analysis

![Root Cause Analysis](docs/screenshots/rca.png)

### Knowledge Base

![Knowledge Base](docs/screenshots/rag.png)

## Core Features

### 1. Data Engineering and Business Analytics

- Processes nine relational datasets from the Brazilian Olist e-commerce dataset.
- Implements raw, cleaned and analytical data layers using DuckDB.
- Performs data quality checks, missing-value handling and analytical reconciliation.
- Provides business KPIs, monthly trends, category performance and regional analytics.

### 2. Machine Learning Demand Forecasting

- Implements time-series feature engineering using lagged demand, rolling statistics and calendar features.
- Evaluates statistical baselines, Ridge Regression, Random Forest and XGBoost.
- Implements expanding-window backtesting and recursive forecasting.
- Supports historical forecasts with configurable horizons of 1–30 days.
- Evaluates model performance using MAE, RMSE, MAPE, WAPE and forecast bias.

### 3. Anomaly Detection and Root Cause Analysis

- Detects unusual business KPI movements using historical weekday comparisons and statistical thresholds.
- Implements Isolation Forest for multivariate anomaly detection.
- Decomposes GMV changes into order-volume and average-order-value effects.
- Identifies category, regional and seller-level contributions.
- Generates evidence-based business recommendations using deterministic rules.

### 4. Hybrid Text-to-SQL

- Converts natural-language questions into analytical SQL queries.
- Uses predefined SQL templates for standard business KPIs.
- Uses a local language model for flexible analytical questions.
- Validates generated queries using SQLGlot.
- Restricts database access to approved analytical views and read-only execution.
- Implements execution feedback and bounded retries.

### 5. Retrieval-Augmented Generation

- Uses section-aware document chunking.
- Generates 384-dimensional embeddings using all-MiniLM-L6-v2 through FastEmbed.
- Performs semantic similarity search using FAISS.
- Implements similarity thresholds, evidence selection and source citations.
- Uses structured outputs and controlled abstention when evidence is insufficient.

### 6. Agentic AI Orchestration

- Uses LangGraph for stateful workflow orchestration.
- Routes questions to SQL analytics, forecasting, root cause analysis or document retrieval.
- Uses Qwen 2.5 3B through Ollama for local inference.
- Separates language-model reasoning from deterministic numerical calculations.
- Provides controlled handling of unsupported questions and service failures.

### 7. Interactive Application

- Multipage Streamlit frontend.
- FastAPI REST backend.
- Interactive Plotly visualizations.
- Conversational business assistant.
- Forecast generation and CSV export.
- Evidence-based responses and technical details.

## System Architecture

```mermaid
flowchart TD
    U[Business User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]
    API --> LG[LangGraph Router]

    LG --> SQL[Hybrid Text-to-SQL]
    LG --> ML[Demand Forecasting]
    LG --> RCA[Root Cause Analysis]
    LG --> RAG[Knowledge Retrieval]
    LG --> UN[Unsupported Question Handler]

    SQL --> DB[(DuckDB)]
    RCA --> DB
    ML --> MODEL[Trained Forecast Models]
    RAG --> VS[(FAISS Vector Store)]

    LG --> LLM[Qwen 2.5 3B via Ollama]
    SQL --> LLM
    RCA --> LLM
    RAG --> LLM

    SQL --> RES[Structured Response]
    ML --> RES
    RCA --> RES
    RAG --> RES
    UN --> RES

    RES --> UI
```

Dedicated dashboard and forecasting endpoints can also access their respective services directly without LLM routing.

## Technology Stack

| Layer                | Technologies                          |
| -------------------- | ------------------------------------- |
| Programming          | Python, SQL                           |
| Data Engineering     | DuckDB, Pandas, NumPy                 |
| Machine Learning     | Scikit-learn, XGBoost                 |
| Anomaly Detection    | Statistical methods, Isolation Forest |
| Large Language Model | Qwen 2.5 3B, Ollama                   |
| Agent Orchestration  | LangGraph                             |
| Embeddings           | FastEmbed, all-MiniLM-L6-v2           |
| Vector Database      | FAISS                                 |
| SQL Validation       | SQLGlot                               |
| Backend              | FastAPI, Pydantic, Uvicorn            |
| Frontend             | Streamlit, Plotly                     |
| Testing              | Pytest                                |
| Version Control      | Git, GitHub                           |

## Dataset

The project uses the publicly available Brazilian E-Commerce Public Dataset by Olist.

Dataset: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset includes orders, customers, products, sellers, payments, reviews, order items, geolocation and product category translations.

All financial metrics are expressed in Brazilian Real (BRL). GMV represents delivered merchandise value and should not be interpreted as company revenue.

## Machine Learning Evaluation

Final retrospective holdout evaluation:

| Model          |   MAE |  RMSE |   WAPE |
| -------------- | ----: | ----: | -----: |
| Seasonal Naive | 42.40 | 56.32 | 15.77% |
| XGBoost Hybrid | 58.84 | 69.95 | 21.88% |

The selected hybrid model performed well during validation but underperformed the seasonal naive baseline on the final holdout period.

This highlights the importance of baseline comparisons, temporal validation, distribution changes and honest model evaluation.

The application is a historical forecasting demonstration, not a live demand prediction service.

## RAG Evaluation

The final RAG configuration was evaluated on a 24-question development benchmark.

| Metric                               | Result |
| ------------------------------------ | -----: |
| Overall benchmark pass rate          |  87.5% |
| Relevant retrieval hit rate          |   100% |
| Evidence recall                      |    75% |
| Citation integrity                   |   100% |
| Unsupported question rejection       |   100% |
| Prompt injection benchmark rejection |   100% |

These results are based on a small, reused development benchmark and do not establish generalization to unseen questions or production-level reliability.

## Project Structure

```text
OpsIQ_Van/
├── backend/
│   ├── agents/
│   ├── schemas/
│   ├── services/
│   ├── workflows/
│   └── main.py
├── frontend/
│   ├── pages/
│   ├── api_client.py
│   └── app.py
├── ml/
├── config/
├── data/
├── rag/
│   └── documents/
├── evaluation/
│   ├── benchmarks/
│   └── results/
├── artifacts/
│   ├── reports/
│   └── plots/
├── scripts/
├── tests/
├── docs/
├── requirements.txt
└── README.md
```

## Local Installation

### Prerequisites

- Python 3.12
- Git
- Ollama
- Approximately 8 GB RAM or more

### Clone the repository

```bash
git clone https://github.com/Vandana56s/OpsIQ_Van.git
cd OpsIQ_Van
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download the language model

```bash
ollama pull qwen2.5:3b
```

### Prepare data and generated artifacts

Download the Olist dataset and place the source CSV files inside `data/raw/`.

The generated DuckDB database, trained models, embedding model cache and FAISS index are excluded from version control.

Rebuild the analytical database, forecasting artifacts and vector store using the corresponding scripts in the repository before launching the application.

## Run the Application

Start the following services in separate terminals from the project root.

### Terminal 1 — Ollama

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve
```

### Terminal 2 — FastAPI

```bash
source .venv/bin/activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Terminal 3 — Streamlit

```bash
source .venv/bin/activate
PYTHONPATH="$PWD" python -m streamlit run frontend/app.py --server.address 127.0.0.1
```

Application: http://localhost:8501

API documentation: http://127.0.0.1:8000/docs

## Example Business Questions

- What is the total GMV?
- How many orders were placed in July 2018?
- Which five product categories have the highest GMV?
- Forecast demand for the next seven days.
- Why did GMV decline on 2018-07-12?
- How is cancellation rate defined?
- What is the cancellation escalation policy?

For forecasting, select the desired horizon. For root cause analysis, provide a historical analysis date.

## Testing

```bash
python -m pytest tests/ -q
```

Latest local test result:

```text
527 passed in 15.05s
```

## Design Decisions

- Local inference avoids dependency on paid LLM APIs.
- Deterministic calculations improve numerical reliability.
- Hybrid Text-to-SQL reduces latency and semantic errors for common business KPIs.
- Structured outputs improve consistency between AI components.
- Evidence-based retrieval reduces unsupported claims.
- Modular services simplify testing and future extension.

## Limitations

- The system uses historical data rather than live business data.
- The hybrid forecasting model underperformed the seasonal baseline on the final holdout.
- Flexible LLM-generated SQL may still contain semantic errors.
- RAG and SQL demonstration results are based on limited development examples.
- The local language model has limited reasoning capabilities.
- Root cause analysis identifies contributing factors and associations, not proven causal relationships.
- The application does not implement production authentication, distributed infrastructure or persistent conversational memory.
- Business escalation policies are demonstration rules, not official Olist policies.

## Future Improvements

- Independent evaluation on unseen business questions.
- Improved forecasting under distribution changes.
- Expanded semantic SQL validation.
- Hybrid lexical and semantic retrieval.
- Production monitoring and authentication.
- Live data integration.

## Author

**Vandana Sharma**

B.Tech, Mechanical Engineering — MNNIT Allahabad

Interested in Data Science, Machine Learning, Agentic AI and Business Analytics.

GitHub: https://github.com/Vandana56s
