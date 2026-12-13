import json, os, uuid
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command
from agent.graph import build_graph
from services.analysis import to_markdown

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", layout="wide")
ss = st.session_state
ss.setdefault("graph", build_graph())
ss.setdefault("result", None)
ss.setdefault("history", [])

def run(payload):
    """Start or resume the graph on the current thread."""
    try:
        with st.spinner("Scouting the market. This can take a minute."):
            ss.result = ss.graph.invoke(payload, {"configurable": {"thread_id": ss.thread}})
    except Exception as exc:  # never show details that might contain keys
        st.error(f"The run failed ({type(exc).__name__}). Check your keys and model name, then try again.")
        st.stop()
    st.rerun()

with st.sidebar:
    st.title("Talent Market Scout")
    if st.button("New analysis", use_container_width=True):
        ss.result = None
        st.rerun()
    for key in ("GEMINI_API_KEY",):
        st.caption(f"{key}: {'set' if os.getenv(key) else 'missing'}")
    if ss.history:
        st.subheader("This session")
        for item in ss.history:
            st.caption(item)
    st.caption("Evidence-backed hiring briefs from [Arbeitnow](https://www.arbeitnow.com) job ads.")

result = ss.result
if result is None:
    st.header("What does the market look like for your next hire?")
    with st.form("request"):
        a, b = st.columns(2)
        role = a.text_input("Job role", placeholder="Data Analyst")
        place = b.text_input("Location", placeholder="Bangalore")
        level = a.selectbox("Seniority", ["", "Entry", "Mid-level", "Senior", "Lead"])
        kind = b.selectbox("Employment type", ["", "Full-time", "Part-time", "Contract", "Internship"])
        mode = a.selectbox("Work mode", ["", "On-site", "Hybrid", "Remote"])
        money = b.selectbox("Currency", ["", "INR", "USD", "GBP", "EUR"])
        extra = st.text_area("Additional requirements")
        if st.form_submit_button("Analyse market", type="primary"):
            if not role.strip() or not place.strip():
                st.warning("Enter both a job role and a location.")
            else:
                ss.thread = str(uuid.uuid4())
                ss.history.append(f"{role} in {place}")
                run({"job_role": role, "location": place, "seniority": level, "employment_type": kind,
                     "work_mode": mode, "currency": money, "user_requirements": extra})
elif "__interrupt__" in result:
    st.header("A few details first")
    questions = result["__interrupt__"][0].value["questions"]
    with st.form(f"clarify-{ss.thread}-{len(result['clarification_answers'])}"):
        answers = [st.text_input(q) for q in questions]
        if st.form_submit_button("Resume analysis", type="primary"):
            if all(x.strip() for x in answers):
                run(Command(resume=answers))
            st.warning("Answer every question to continue.")
elif not result["market_brief"]:
    st.error("No brief was produced because job search failed: " + "; ".join(set(result["errors"])))
else:
    brief, a = result["market_brief"], result["analysis_results"]
    st.header(f"{result['job_role']} in {result['location']}")
    st.write(brief["summary"])
    for col, (label, value) in zip(st.columns(4), [("Jobs fetched", len(result["job_postings"])),
            ("Relevant unique", a["total"]), ("Companies hiring", a["companies"]),
            ("Salary disclosure", f"{a['disclosure_pct']}%")]):
        col.metric(label, value)
    st.subheader(f"Hiring outlook: {brief['outlook']}")
    st.write(brief["outlook_reason"])
    left, right = st.columns(2)
    if a["salaries"]:
        left.plotly_chart(px.histogram(x=a["salaries"], title=f"Annual salary ({a['currency']})"))
    if a["skills"]:
        right.plotly_chart(px.bar(pd.DataFrame(a["skills"]), x="postings", y="skill", orientation="h",
                                  title="Top skills").update_yaxes(autorange="reversed"))
    if a["total"]:
        left.plotly_chart(px.bar(pd.DataFrame(a["employers"], columns=["employer", "postings"]),
                                 x="employer", y="postings", title="Top employers"))
        right.plotly_chart(px.bar(pd.DataFrame(a["dates"], columns=["date", "postings"]),
                                  x="date", y="postings", title="Postings by date"))
    st.subheader("Evidence and confidence")
    st.dataframe(pd.DataFrame(brief["insights"]), hide_index=True)
    st.subheader("Recommendations")
    st.markdown(f"**Title:** {brief['suggested_title']}  \n**Salary band:** {brief['salary_band']}  \n"
                f"**Lead skills:** {', '.join(brief['top_skills'])}  \n**Strategy:** {brief['strategy']}")
    with st.expander("Run notes"):
        st.json(brief["run_notes"])
    x, y = st.columns(2)
    x.download_button("Download JSON", json.dumps(brief, indent=2), "brief.json")
    y.download_button("Download Markdown", to_markdown(brief), "brief.md")
