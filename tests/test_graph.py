"""Mocked tests: no API calls."""
from langgraph.types import Command
import agent.graph as g
from agent.schemas import Batch, Clarity, Narrative, Plan
from services.analysis import analyse, dedupe

class FakeSearch:
    def invoke(self, args):
        return {"jobs": [], "error": None}

def fake_ask(schema, prompt):
    if schema is Clarity:
        clear = '"clarification_answers": []' not in prompt
        return Clarity(is_clear=clear, questions=[] if clear else ["Which kind?"], job_role="Engineer",
                       location="Texas", country="us")
    if schema is Plan:
        return Plan(titles=["Engineer"], location="Texas", max_days_old=30)
    if schema is Batch:
        return Batch(postings=[])
    return Narrative(summary="No ads.", suggested_title="Engineer", strategy="Widen.",
                     outlook="Hard to fill", outlook_reason="No evidence.")

def test_pause_resume_and_retry_limit(monkeypatch):
    monkeypatch.setattr(g, "ask", fake_ask)
    monkeypatch.setattr(g, "call_tools", lambda prompt: [])
    monkeypatch.setattr(g, "search_jobs", FakeSearch())
    graph, config = g.build_graph(), {"configurable": {"thread_id": "t"}}
    paused = graph.invoke({"job_role": "Engineer", "location": "Texas"}, config)
    assert "__interrupt__" in paused
    done = graph.invoke(Command(resume=["Software"]), config)
    assert done["retry_count"] == 2
    assert done["market_brief"]["run_notes"]["answers"] == ["Software"]

def test_dedupe_salary_and_skills():
    job = {"id": "1", "salary_min": 100000, "salary_max": 120000}
    assert len(dedupe([job, job])) == 1
    out = analyse([job], {"1": ["Postgres", "PostgreSQL"]}, "us", "")
    assert out["salary"]["median"] == 110000
    assert out["skills"][0]["postings"] == 1
