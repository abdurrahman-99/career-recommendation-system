# Career Recommendation System (Agentic AI)

A chat agent that talks to a university student, learns their skills and
interests, and recommends careers. The scoring is done by Python tools, the
model only talks and explains. It remembers each student across chats.

Built with LangChain (`create_agent`), Groq (`gpt-oss-20b`), SQLite for memory,
LangSmith for tracing and evaluation, and a Streamlit front end.

## Setup

1. Python 3.10 or newer.
2. Create and activate a virtual environment, then install the packages:

```
python -m venv venv
venv\Scripts\activate          # Windows (PowerShell: venv\Scripts\Activate.ps1)
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your own keys:

| Key | Where to get it |
|---|---|
| `GROQ_API_KEY` | console.groq.com -> API Keys (free) |
| `LANGSMITH_API_KEY` | smith.langchain.com -> Settings -> API Keys (free) |

Never commit `.env` (it is already in `.gitignore`).

## Run

Web interface (main way):

```
streamlit run app.py
```

Then open http://localhost:8501 if the browser does not open by itself.

Terminal version (same agent):

```
python chat.py
```

Commands in the terminal: `/new`, `/switch`, `/memory`, `/forget`, `/exit`.

## Evaluation (LangSmith)

```
python evals.py
```

This runs 12 questions against two versions (plain LLM and our agent), scores
them with an LLM judge and three code checks, and uploads both experiments to
LangSmith. Open LangSmith -> Datasets -> `career-advisor-eval` -> select both
experiments -> Compare. The script waits between questions because of the Groq
free-tier limit, so it takes several minutes.

## Files

| File | What it does |
|---|---|
| `llm.py` | Creates the model with `init_chat_model` |
| `tools.py` | Career data (14 careers, built in) and the agent's tools |
| `memory.py` | Long-term memory: `Context`, `save_memory` tool, SQLite store |
| `agent.py` | System prompt, middleware, `create_agent`, short-term memory |
| `app.py` | Streamlit chat UI with a live "agent steps" box |
| `chat.py` | Terminal chat |
| `evals.py` | LangSmith dataset, evaluators and experiments |

## Sample data

The career data is inside `tools.py` (`CAREERS`), so the project runs on any
machine with no extra files. `chats.db` and `memory.db` are created on the
first run.

## Tools

| Tool | Purpose |
|---|---|
| `list_known_options` | Lists the skills and interests the system knows |
| `match_careers` | Scores every career for the student, returns the top 5 |
| `get_career_details` | Degree, skills, interests and courses of one career |
| `get_skill_gap` | Skills the student has and still needs for a career |
| `save_report` | Saves a text report in `reports/` (only when asked) |
| `save_memory` | Saves a lasting fact about the student for later chats |
