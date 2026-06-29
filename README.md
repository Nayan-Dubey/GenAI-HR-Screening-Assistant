# 🎯 GenAI HR Screening Assistant

A production-ready AI-powered resume screening system built with FastAPI, Streamlit, OpenAI GPT-4o-mini, and FAISS. Screen candidates against job descriptions in seconds with bias detection built in.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **Resume Parsing** | PDF upload or text paste → 13 structured fields via PyMuPDF + GPT-4o-mini |
| **Semantic Similarity** | all-MiniLM-L6-v2 embeddings + FAISS cosine similarity score |
| **AI Screening** | Few-shot GPT-4o-mini → fit score, strengths, gaps, recommendation |
| **Bias Detection** | 5 dimensions: gender, age, name origin, location, education prestige |
| **Batch Mode** | Screen up to 10 resumes simultaneously, export CSV |
| **Beautiful UI** | Dark-themed Streamlit with custom CSS, animated metrics, skill chips |

---

## 🚀 Quick Start (Local)

### Prerequisites
- Python 3.11
- Docker & docker-compose (optional but recommended)
- OpenAI API key

### Option A — Docker (Recommended)

```bash
git clone <repo-url>
cd genai-hr-screening

cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

docker-compose up --build
```

- **API:** http://localhost:8000
- **UI:** http://localhost:8501
- **Docs:** http://localhost:8000/docs

### Option B — Local Python

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env

# Terminal 1 — FastAPI
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Streamlit
streamlit run ui/streamlit_app.py
```

---

## 🌐 Deploy to Render

1. Push your code to GitHub
2. Go to [render.com](https://render.com) → **New → Blueprint**
3. Connect your repo — Render reads `render.yaml` automatically
4. Create an **Environment Group** named `hr-screening-secrets` with:
   - `OPENAI_API_KEY` = your OpenAI key
5. Click **Apply** — both services deploy automatically

No other manual steps required.

---

## 📡 API Reference

### `GET /health`
Health check for Render/uptime monitors.
```json
{"status": "ok", "service": "genai-hr-screening"}
```

### `POST /screen`
Screen a single candidate from raw text.

**Request:**
```json
{
  "resume_text": "Jane Smith | Senior Engineer...",
  "job_description": "We're hiring a senior backend engineer...",
  "include_bias_audit": true,
  "model": "gpt-4o-mini",
  "openai_api_key": "sk-..."
}
```

**Response:**
```json
{
  "fit_score": 87,
  "similarity_score": 73.4,
  "screening_result": {
    "fit_score": 87,
    "summary": "Strong match with 8 years...",
    "strengths": ["Python expertise", "..."],
    "gaps": ["No GCP experience", "..."],
    "recommendation": "Strong Yes",
    "matched_skills": ["Python", "AWS", "..."],
    "missing_skills": ["GCP"]
  },
  "bias_audit": {
    "bias_detected": false,
    "flags": [],
    "clean": true
  },
  "parsed_resume": {
    "name": "Jane Smith",
    "email": "jane@example.com",
    ...
  },
  "processing_time_ms": 3421
}
```

### `POST /screen/upload`
Multipart form upload with PDF file.

**Form fields:** `file` (PDF), `job_description`, `include_bias_audit`, `model`, `openai_api_key`

### `POST /batch`
Screen up to 10 resumes against one JD.

```json
{
  "resumes": [
    {"resume_text": "...", "candidate_name": "Alice"},
    {"resume_text": "...", "candidate_name": "Bob"}
  ],
  "job_description": "...",
  "include_bias_audit": true
}
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI (8501)                   │
│  ┌─────────────┐ ┌──────────────┐ ┌──────────────────┐  │
│  │  Single Tab │ │  Batch Tab   │ │    About Tab     │  │
│  └──────┬──────┘ └──────┬───────┘ └──────────────────┘  │
└─────────┼───────────────┼──────────────────────────────┘
          │  HTTP/REST    │
┌─────────▼───────────────▼──────────────────────────────┐
│                  FastAPI Backend (8000)                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │  Parser  │ │ Embedder │ │ Screener │ │  Auditor │   │
│  │ PyMuPDF  │ │  FAISS   │ │  GPT-4o  │ │  GPT-4o  │   │
│  │ + GPT    │ │ MiniLM   │ │  -mini   │ │  -mini   │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
genai-hr-screening/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes + CORS
│   ├── parser.py        # PDF extraction + LLM parsing
│   ├── embedder.py      # FAISS similarity scoring
│   ├── screener.py      # Structured AI assessment
│   └── bias_audit.py    # 5-dimension bias detection
├── ui/
│   └── streamlit_app.py # Dark-themed frontend
├── prompts/
│   ├── system_prompt.txt        # Screener system prompt
│   ├── few_shot_examples.json   # 3 few-shot examples
│   └── bias_audit_prompt.txt    # Bias auditor prompt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── README.md
```

---

## ⚙️ Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key |
| `API_BASE_URL` | No | `http://localhost:8000` | FastAPI URL (for local dev) |
| `STREAMLIT_API_URL` | No | `$API_BASE_URL` | FastAPI URL (for Streamlit) |
| `ENVIRONMENT` | No | `development` | `development` or `production` |

---

## 💰 Cost Estimate

Per screening (single resume):
- Parsing: ~800 tokens → ~$0.0001
- Screening: ~2,000 tokens → ~$0.0003  
- Bias audit: ~1,500 tokens → ~$0.0002
- **Total: ~$0.0006 per candidate** (gpt-4o-mini pricing)

---

## 🛡️ Security Notes

- API keys are never logged or stored server-side
- UI accepts keys via password field stored only in session state
- Non-root Docker user
- 10 MB PDF size limit
- CORS allows all origins by default (restrict in production)

---

## 📄 License

MIT
