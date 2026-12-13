"""Arbeitnow public feed as a LangChain tool. No key; no server-side search, so filtering is local."""
import html, re, time
from datetime import datetime, timezone
from functools import lru_cache
import requests
from langchain_core.tools import tool

URL = "https://www.arbeitnow.com/api/job-board-api"

@lru_cache(maxsize=20)
def _page(number: int, hour: int) -> tuple:
    """One feed page, cached for the current hour. Failures raise, so they are not cached."""
    for attempt in range(3):
        r = requests.get(URL, params={"page": number}, timeout=20)
        if r.status_code != 429 and r.status_code < 500:
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return tuple(r.json()["data"])

def _normalise(j: dict) -> dict:
    text = html.unescape(re.sub(r"<[^>]+>", " ", j.get("description", "")))
    return {"id": j.get("slug"), "title": j.get("title", ""), "company": {"display_name": j.get("company_name")},
            "location": {"display_name": j.get("location", "")}, "redirect_url": j.get("url"),
            "created": datetime.fromtimestamp(j.get("created_at", 0), timezone.utc).isoformat(),
            "description": " ".join(text.split())}

def _matches(wanted: str, title: str) -> bool:
    kinds = r"developer|engineer|entwickler"
    title = title.lower()
    if re.search(kinds, wanted.lower()):
        return bool(re.search(kinds, title))  # Gemini checks relevance later
    return all(word in title for word in wanted.lower().split())

@tool
def search_jobs(job_title: str, location: str = "", date_range: int = 30, pages: int = 10,
                remote_only: bool = False, country: str = "") -> dict:
    """Search recent Arbeitnow postings (mostly Germany and Europe). Every word of job_title must be
    in the posting title. location is a city, or empty for anywhere. date_range is max age in days."""
    words = job_title.lower().split()
    place = location.strip().lower()
    place = " ".join(re.sub(r"\b(entire|whole|city|of|germany|deutschland)\b|,", " ", place).split())
    if place in {"germany", "deutschland", "europe", "anywhere", "remote"}:
        place = ""
    oldest = time.time() - date_range * 86400
    jobs, error = [], None
    for number in range(1, min(max(pages, 1), 10) + 1):
        try:
            batch = _page(number, int(time.time() // 3600))
        except (requests.RequestException, ValueError, KeyError) as exc:
            error = f"Arbeitnow request failed ({type(exc).__name__})."
            break
        if not batch:
            break
        jobs += [_normalise(j) for j in batch
                 if all(w in j.get("title", "").lower() for w in words)
                 and place in j.get("location", "").lower()
                 and j.get("created_at", 0) >= oldest
                 and (not remote_only or j.get("remote"))]
    return {"jobs": jobs, "error": error}
