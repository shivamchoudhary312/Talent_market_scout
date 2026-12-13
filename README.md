# Talent Market Scout Agent
Turns a hiring request into an evidence-backed talent market brief (LangGraph, LangChain, Gemini, Arbeitnow, Streamlit).

## Setup (Windows PowerShell, Python 3.11)
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .env.example .env   # then add your keys
    streamlit run app.py
    python -m pytest

Key: Gemini from aistudio.google.com. Arbeitnow needs no key.

## Graph
    intake_request -> assess_request_clarity <-> clarify_request (interrupt)
      -> create_search_plan -> fetch_jobs -> deduplicate_jobs -> assess_posting_sufficiency
      -> [broaden_search -> fetch_jobs, max 2] -> analyse_jobs -> generate_market_brief

- **Pause/resume:** `interrupt()` pauses; the UI resumes with `Command(resume=answers)` on the same `thread_id`; `MemorySaver` holds state. At most two question rounds.
- **Tool calling:** `search_jobs` is bound to the model, which chooses the arguments.
- **Evidence:** numbers are computed in Python. The LLM only judges relevance, extracts skills and writes the narrative.
- **Confidence:** High = 50+ postings and 40%+ data coverage; Medium = 15+ and 15%+; otherwise Low.

## Known limitations
Arbeitnow covers mostly Germany and Europe, has no salary field and no keyword search (filtered locally from recent pages); no candidate supply data; paused runs are lost on restart.
