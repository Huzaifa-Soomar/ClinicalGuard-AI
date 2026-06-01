# ClinicalGuard AI

<div align="center">

**Real-time AI Monitoring & Auditing Agent for Healthcare Clinical Decision Systems**

[![Google Cloud Rapid Agent Hackathon](https://img.shields.io/badge/Google%20Cloud-Rapid%20Agent%20Hackathon-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)](https://cloud.google.com)
[![Arize AI Partner Track](https://img.shields.io/badge/Arize%20AI-Partner%20Track-7C3AED?style=for-the-badge)](https://arize.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Gemini 2.5 Pro](https://img.shields.io/badge/Gemini-2.5%20Pro-EA4335?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)

</div>

---

## The Problem

Hospitals increasingly rely on AI to assist with triage, diagnosis, and treatment risk scoring. But **AI models degrade silently**. When a model's training distribution no longer matches the live patient population — due to seasonal shifts, demographic changes, or equipment upgrades — its predictions become unreliable. Clinicians trust bad recommendations, and nobody is watching.

This isn't a hypothetical risk. Healthcare AI drift has been documented in sepsis prediction, COVID-19 severity models, and imaging classifiers. **The consequence is patient harm.**

ClinicalGuard AI is the safety layer that catches this before it reaches a patient.

---

## What It Does

ClinicalGuard AI is a **true multi-step autonomous agent** — not a chatbot. It reasons, plans, and executes an end-to-end safety pipeline with no human triggers between steps:

1. **Receives** a stream of AI clinical predictions (diagnosis codes, confidence scores, triage risk flags)
2. **Logs** every prediction to **Arize AI via MCP** for full observability and distributed tracing
3. **Runs drift detection** via Arize MCP — computes Population Stability Index (PSI) comparing current predictions vs. the 200-prediction baseline
4. **If PSI > 0.2** (drift threshold exceeded), passes the full drift report + patient context to **Gemini 2.5 Pro**
5. **Gemini generates** a plain-English clinical alert: what drifted, why it matters, severity level (Low / Medium / High / Critical), and recommended action
6. **Stores** the complete alert (prediction + drift report + Gemini explanation + timestamp) in **Google Cloud Firestore** for audit trail
7. **Pushes** the alert to a **real-time Streamlit dashboard** visible to clinicians with live chart updates

The entire pipeline completes in **under 15 seconds** end-to-end.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          ClinicalGuard AI Pipeline                          │
└─────────────────────────────────────────────────────────────────────────────┘

  Patient Data Stream          Clinical AI Model
  (mock_data/patient_stream)   (ICD-10 predictions)
          │                           │
          └───────────────┬───────────┘
                          ▼
              ┌───────────────────────┐
              │   FastAPI Backend     │  POST /predict
              │   (api/server.py)     │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │  ClinicalGuard Agent  │  agent/pipeline.py
              │  (6-step pipeline)    │
              └─┬─────────┬──────────┘
                │         │
     ┌──────────▼──┐   ┌──▼──────────────┐
     │  Arize MCP  │   │  Gemini 2.5 Pro  │
     │             │   │  (Vertex AI)     │
     │ log_predict │   │                  │
     │ get_drift   │   │ generate_alert() │
     │ query_traces│   │ answer_nl_query()│
     └──────────┬──┘   └──┬──────────────┘
                │          │
                └────┬─────┘
                     │
         ┌───────────▼──────────┐
         │  Google Firestore    │  Audit log storage
         │  clinicalguard_alerts│
         └───────────┬──────────┘
                     │
         ┌───────────▼──────────┐
         │  Streamlit Dashboard │  Real-time clinical UI
         │  dashboard/app.py    │  (polls /alerts every 3s)
         └──────────────────────┘
```

---

## Tech Stack

| Technology | Purpose | Why Chosen |
|---|---|---|
| **Gemini 2.5 Pro** (Vertex AI) | Clinical alert generation, NL queries | Most capable multimodal model; JSON output mode; hackathon requirement |
| **Arize AI MCP** | AI observability, drift detection, tracing | Official hackathon partner; MCP tools: `log_prediction`, `get_drift_report`, `query_traces`, `get_performance_metrics` |
| **Google Cloud Firestore** | Audit log & alert persistence | Serverless NoSQL; real-time capable; GCP-native |
| **Google Cloud Run** | Backend hosting | Serverless; auto-scaling; Dockerfile-ready |
| **FastAPI + Uvicorn** | REST API layer | Async-native; automatic OpenAPI docs; fast |
| **Streamlit** | Clinician dashboard | Rapid UI; Python-native; Streamlit Cloud deploy |
| **OpenTelemetry + Arize OTel** | Distributed tracing (MCP layer) | Industry standard; Arize Phoenix integration |
| **pandas + scikit-learn** | PSI calculation helpers | Battle-tested data processing |
| **Python 3.11** | Runtime | Async performance; type hints |

---

## Project Structure

```
clinicalguard-ai/
├── LICENSE                          # MIT license
├── README.md                        # This file
├── .env.example                     # Environment variable template
├── requirements.txt                 # All pip dependencies
│
├── agent/
│   ├── __init__.py
│   ├── pipeline.py                  # ← Core: 6-step autonomous agent
│   ├── arize_client.py              # ← Arize MCP tool calls
│   ├── gemini_client.py             # ← Gemini 2.5 Pro integration
│   └── alert_engine.py             # ← PSI threshold + severity logic
│
├── mock_data/
│   ├── __init__.py
│   ├── patient_stream.py            # ← Realistic triage prediction generator
│   └── drift_injector.py           # ← Distribution shift injector (demo)
│
├── api/
│   ├── __init__.py
│   └── server.py                    # ← FastAPI server (8 endpoints)
│
├── dashboard/
│   └── app.py                       # ← Streamlit real-time dashboard
│
└── tests/
    └── test_pipeline.py             # ← 40+ integration tests
```

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- A Google Cloud project with billing enabled
- An Arize AI account (free tier works for the hackathon)
- `gcloud` CLI installed and authenticated

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-org/clinicalguard-ai.git
cd clinicalguard-ai
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your credentials:

```env
# Google Cloud
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
VERTEX_AI_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-pro

# Arize AI (get from app.arize.com → Settings → API Keys)
ARIZE_API_KEY=your-arize-api-key
ARIZE_SPACE_KEY=your-arize-space-key

# Firestore
FIRESTORE_COLLECTION=clinicalguard_alerts

# Pipeline tuning
DRIFT_THRESHOLD=0.2
STREAM_INTERVAL_SECONDS=5
```

### Step 5 — Set Up Google Cloud

```bash
# Authenticate
gcloud auth application-default login

# Enable required APIs
gcloud services enable aiplatform.googleapis.com \
                       firestore.googleapis.com \
                       run.googleapis.com

# Create Firestore database (if not exists)
gcloud firestore databases create --location=us-central1
```

### Step 6 — Create an Arize Account

1. Sign up at [app.arize.com](https://app.arize.com)
2. Create a Space
3. Copy your **API Key** and **Space Key**
4. Paste them into your `.env` file

### Step 7 — Run the Backend

```bash
uvicorn api.server:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.
API docs: `http://localhost:8000/docs`

### Step 7b — (Optional) Local Arize Phoenix Tracing

Run Phoenix locally to view prediction traces in a UI — **no Arize cloud keys required**.

**Terminal 1 — Phoenix server:**
```bash
pip install arize-phoenix
python -m phoenix.server.main
```
Open the UI at **http://localhost:6006**

**Terminal 2 — API with Phoenix export:**
Add to your `.env`:
```env
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces
PHOENIX_PROJECT_NAME=clinicalguard-ai
PHOENIX_API_KEY=
```
Then start the API as in Step 7. Every `/predict` call sends OTel spans to Phoenix.

### Step 8 — Run the Dashboard

In a **new terminal** (with the venv activated):

```bash
streamlit run dashboard/app.py
```

Dashboard opens at `http://localhost:8501`.

### Step 9 — Run Tests

```bash
pytest tests/test_pipeline.py -v
```

---

## Demo Walkthrough

1. Open the Streamlit dashboard at `http://localhost:8501`
2. Click **"▶ Start Patient Stream"** in the sidebar
   - The system begins generating one patient prediction every 5 seconds
   - The confidence trend chart updates in real time
3. Click **"💥 Simulate Drift"**
   - The patient distribution instantly shifts (age μ→72, severity μ→8)
   - Within 2-3 predictions, PSI exceeds 0.2
   - Gemini 2.5 Pro generates a clinical alert
   - The alert appears in the feed with severity badge and recommended action
4. Ask a question in the **"Ask About Alerts"** box:
   > *"Why was the last patient flagged and what should the care team do?"*
5. View the **Full Audit Log** table at the bottom for the complete record

The full demo (from stream start to alert on screen) completes in **under 10 seconds**.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Run a prediction through the full agent pipeline |
| `GET` | `/alerts` | List alerts (`?severity=High&limit=20`) |
| `POST` | `/simulate-drift` | Inject distribution drift (`duration_seconds`) |
| `POST` | `/start-stream` | Start background prediction stream |
| `POST` | `/stop-stream` | Stop background stream |
| `GET` | `/health` | System health (Arize, Gemini, Firestore) |
| `GET` | `/metrics` | 24h summary metrics |
| `GET` | `/stream-status` | Current stream and drift state |
| `GET` | `/traces` | Recent Arize prediction traces |
| `POST` | `/nl-query` | Natural language query (Gemini powered) |

Full interactive docs at `/docs` (Swagger UI).

---

## Deployment

### Deploy Backend to Cloud Run

```bash
# Build and deploy
gcloud run deploy clinicalguard-api \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GOOGLE_CLOUD_PROJECT=your-project-id \
  --set-env-vars ARIZE_API_KEY=your-key \
  --set-env-vars ARIZE_SPACE_KEY=your-space-key \
  --set-env-vars GEMINI_MODEL=gemini-2.5-pro \
  --set-env-vars FIRESTORE_COLLECTION=clinicalguard_alerts
```

### Deploy Dashboard to Streamlit Cloud

1. Push this repo to GitHub (public)
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → select `dashboard/app.py`
4. Add your secrets in the Streamlit Cloud dashboard
5. Set `API_BASE_URL` to your Cloud Run URL

---

## Graceful Degradation

ClinicalGuard AI is designed to **never crash in production**:

| Failure Mode | Behaviour |
|---|---|
| Arize unreachable | Logs warning; uses local PSI calculation; continues pipeline |
| Gemini timeout | Retries 2x with backoff; uses AlertEngine static fallback message |
| Firestore unavailable | Falls back to in-memory alert store |
| Missing GCP credentials | Runs in local mode with mock responses; all endpoints still functional |

---

## Demo

- 🎥 **Demo Video**: [YouTube Link — TBD after recording]
- 🌐 **Live App**: [Streamlit Cloud URL — TBD after deployment]
- 📊 **Arize Dashboard**: [Arize Space — requires credentials]

---

## Contributing

Pull requests welcome. For major changes, please open an issue first.

```bash
# Run tests before submitting
pytest tests/test_pipeline.py -v --tb=short
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built for the **Google Cloud Rapid Agent Hackathon 2026** · Arize AI Partner Track

*Powered by Gemini 2.5 Pro · Arize AI · Google Cloud · OpenTelemetry*

</div>
