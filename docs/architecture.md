# Talent Market Scout --- Technical Architecture

## 1. Architecture

Talent Market Scout is a Python-based hiring-market research agent built
with **LangGraph**, **Google Gemini**, **LangChain tools**,
**Pydantic**, and a **Streamlit** interface. It retrieves public job
advertisements from the **Arbeitnow Job Board API** and turns relevant
postings into an evidence-backed hiring brief.

The workflow is implemented in `agent/graph.py` as a LangGraph
`StateGraph` using the typed `State` schema in `agent/schemas.py`. Its
main stages are:

1.  **Intake:** stores the original role and location request and
    initializes run state.
2.  **Clarity assessment:** asks Gemini to assess whether the role and
    location are specific enough. The response is validated with the
    Pydantic `Clarity` model.
3.  **Search planning:** Gemini creates a structured plan containing
    related job-title variants, location, and maximum posting age. The
    `Plan` model validates the plan.
4.  **Job retrieval:** the `search_jobs` LangChain `@tool` in
    `tools/arbeitnow_tool.py` retrieves pages from the public Arbeitnow
    feed and filters postings by title, location, age, and optionally
    remote status. The graph asks Gemini for tool calls and then invokes
    the selected search arguments.
5.  **Deduplication and sufficiency check:** `services/analysis.py`
    removes duplicate postings. If fewer than 30 unique postings are
    found, the graph broadens the search and retries up to two times.
6.  **Analysis and brief generation:** Gemini classifies postings and
    extracts skills in batches of up to 40. Deterministic Python
    analysis calculates posting, employer, recency, skill, and available
    compensation statistics. The final narrative is validated with
    Pydantic and returned as a structured brief.

The Streamlit app in `app.py` collects the request, displays the results
and charts, and provides JSON and Markdown downloads.

## 2. Human-in-the-loop

When Gemini identifies an unclear role or location, the graph routes to
`clarify_request`. That node calls LangGraph's `interrupt()` with the
pending questions and pauses execution. The graph is compiled with a
`MemorySaver` checkpointer, and the Streamlit app maintains a thread ID
so the paused run can be resumed. After the user submits answers, the
app resumes the graph with `Command(resume=answers)`. The clarity
assessment then runs again. The graph allows up to two clarification
rounds before proceeding to search planning.

## 3. Failure modes and safeguards

-   **Job API errors / rate limits:** the Arbeitnow client uses request
    timeouts, retries transient rate-limit/server responses, and returns
    an error message if retrieval fails. The graph records retrieval
    errors in its state.
-   **Too few results:** the graph checks the unique-posting count and
    broadens the search up to two times before continuing with the
    available evidence.
-   **Duplicate advertisements:** postings are deduplicated using the
    source ID, with a title/company/location/URL fallback.
-   **Malformed or failed LLM responses:** structured Pydantic outputs
    constrain the expected response shape. Model calls use retries and a
    configured fallback Gemini model.
-   **Unavailable compensation data:** the Arbeitnow feed does not
    provide the salary fields expected by the current salary-analysis
    helper. Therefore, salary statistics should be treated as
    unavailable unless a compatible, verified salary source is added.
    The current code should be checked before presenting any salary
    figures.
-   **Limited source coverage:** the Arbeitnow feed is not a complete
    labour-market census and is weighted toward Germany and Europe.
    Results represent the retrieved feed and search window, not total
    market demand.

## 4. What's next

-   Add sample run artifacts for one clear request and one ambiguous
    request, including the actual clarification questions and final
    JSON/Markdown briefs.
-   Add tests covering API failures, empty results, retry exhaustion,
    malformed model output, and clarification limits.
-   Align the compensation analysis with the actual fields supplied by
    Arbeitnow, or add a separately documented salary data source.
-   Improve geographic and seniority filtering, and make source coverage
    visible in the UI.
-   Consider parallel posting analysis with LangGraph's `Send` API for
    larger datasets, persistent cross-run memory, and deployment of the
    Streamlit application.

**Configuration and privacy:** set `GEMINI_API_KEY`, `GEMINI_MODEL`, and
`GEMINI_FALLBACK_MODEL` in a local `.env` file. Do not commit `.env` or
API credentials. The repository includes `.env.example` for
configuration guidance.
