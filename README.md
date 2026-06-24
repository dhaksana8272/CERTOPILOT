# 🎯 CertPilot AI
### AI-Powered Enterprise Certification Intelligence Platform
**Microsoft Agents League — Reasoning Agents Challenge**

> All data in this project is **100% synthetic** and for demonstration purposes only.
> No real employee data, PII, or customer information is used.

---

## 🏗️ Architecture

```
Learner / Manager Request
         │
         ▼
   Orchestrator Agent
    ┌────┴────┐
    │  Plans  │  Routes to specialist agents
    └────┬────┘
         │
    ┌────┼────┬──────┬────────┬──────────┐
    ▼    ▼    ▼      ▼        ▼          ▼
 Curator Planner Engage  Assess  Manager  Career
 Agent   Agent   Agent   Agent   Agent    Agent
    │       │       │       │       │        │
    └───────┴───────┴───────┴───────┴────────┘
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
         ChromaDB   Semantic    Workload
          (RAG)     Engine      Engine
        [Foundry   [Fabric IQ  [Work IQ
          IQ ≡]       ≡]          ≡]
```

### Reasoning Pattern (per agent)
```
PLANNER → EXECUTOR → CRITIC
```
Every agent decomposes the task, retrieves grounded context, and validates output
before returning a final answer.

---

## 🆓 Free Tech Stack (No Azure Required)

| Component | Tool | Replaces |
|-----------|------|---------|
| LLM | Ollama + Llama 3.2 | Azure OpenAI |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Azure AI Search |
| Vector DB | ChromaDB | Foundry IQ |
| Semantic layer | Python knowledge graph | Fabric IQ |
| Work context | Workload JSON engine | Work IQ |
| Backend API | FastAPI | Hosted Agents |
| Frontend | Streamlit | Azure Portal |

---

## 🚀 Setup (Step-by-Step)

### 1. Clone and create environment

```bash
git clone <your-repo-url>
cd certpilot-ai
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> First run downloads the embedding model (~22MB). This takes 1-2 minutes.

### 3. Install Ollama (for full LLM responses)

Download from https://ollama.com

```bash
# Pull the model (one-time download ~2GB)
ollama pull llama3.2

# Start the server (keep running in a terminal)
ollama serve
```

> **Without Ollama:** The app works in fallback mode with structured rule-based responses.
> All features are still demoable.

### 4. Run the application

**Option A — Streamlit UI (recommended for demo)**
```bash
streamlit run streamlit_app.py
```
Open http://localhost:8501

**Option B — FastAPI backend**
```bash
uvicorn app.main:app --reload
```
Open http://localhost:8000/docs for interactive API docs.

---

## 📁 Project Structure

```
certpilot-ai/
│
├── app/
│   ├── agents/
│   │   ├── base_agent.py          ← Planner→Executor→Critic base class
│   │   ├── learning_agent.py      ← Learning Path Curator (Foundry IQ ≡)
│   │   ├── planner_agent.py       ← Study Planner (Fabric IQ + Work IQ ≡)
│   │   ├── engagement_agent.py    ← Engagement Agent (Work IQ ≡)
│   │   ├── assessment_agent.py    ← Assessment Agent (Foundry IQ ≡)
│   │   ├── manager_agent.py       ← Manager Insights (Fabric IQ ≡)
│   │   ├── career_agent.py        ← Career Growth Agent (bonus)
│   │   └── orchestrator.py        ← Multi-agent coordinator
│   │
│   ├── rag/
│   │   ├── vector_store.py        ← ChromaDB RAG (Foundry IQ ≡)
│   │   └── semantic_engine.py     ← Knowledge graph (Fabric IQ ≡)
│   │
│   ├── data/                      ← Synthetic JSON datasets
│   ├── knowledge_base/            ← Synthetic .txt knowledge documents
│   ├── api/routes.py              ← FastAPI REST endpoints
│   ├── llm_connector.py           ← Ollama + fallback
│   └── main.py                    ← FastAPI app
│
├── streamlit_app.py               ← Full Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 🧠 Microsoft IQ Mapping

| Microsoft IQ Layer | Our Implementation |
|-------------------|-------------------|
| **Foundry IQ** | ChromaDB vector store + sentence-transformers. Indexes 3 synthetic knowledge docs. Retrieves top-k chunks with citations for Learning Path and Assessment agents. |
| **Work IQ** | Workload Context Engine. Reads meeting hours, focus hours, on-call/sprint flags. Used by Study Planner and Engagement agents to adapt schedules. |
| **Fabric IQ** | Semantic Data Engine. Models employees, roles, certifications, skill gaps, readiness scores, and career paths as structured business entities. |

---

## 📊 Agents Overview

| Agent | Role | IQ Layer |
|-------|------|----------|
| Learning Path Curator | Suggests cited learning resources | Foundry IQ |
| Study Planner | Creates capacity-aware schedules | Fabric IQ + Work IQ |
| Engagement Agent | Adapts reminders to work patterns | Work IQ |
| Assessment Agent | Generates grounded practice questions | Foundry IQ |
| Manager Insights Agent | Team-level readiness visibility | Fabric IQ + Work IQ |
| Career Growth Agent | Certification progression roadmap | Fabric IQ |
| Orchestrator | Multi-agent coordination | All |

---

## ⚡ VS Code Recommended Extensions

- Python (ms-python.python)
- Pylance (ms-python.vscode-pylance)
- REST Client (humao.rest-client) — for testing FastAPI
- Thunder Client — alternative API tester

---

## 🔐 Security & Responsible AI

- No API keys committed — `.env` is gitignored
- All data is synthetic with fictitious identifiers (EMP-001, TEAM-A)
- Manager insights use employee IDs not names (privacy-conscious)
- Fallback mode prevents crashes when LLM is unavailable
- No PII in any dataset
- Guardrails: every agent output passes through a Critic validation step

---

## ✅ Challenge Requirements Checklist

- [x] Multi-agent system
- [x] Reasoning (Planner → Executor → Critic per agent)
- [x] Orchestration
- [x] Grounded knowledge (ChromaDB RAG = Foundry IQ)
- [x] Work context (Workload Engine = Work IQ)
- [x] Semantic business layer (Semantic Engine = Fabric IQ)
- [x] Synthetic data only
- [x] Manager insights
- [x] Assessment with citations
- [x] Study planning
- [x] Career progression
- [x] FastAPI deployment story
- [x] Streamlit demo UI
- [x] Responsible AI section
- [x] Demoable end-to-end