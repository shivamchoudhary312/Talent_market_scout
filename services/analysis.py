"""Deterministic statistics: every number comes from retrieved postings."""
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
import numpy as np
import requests

CURRENCY = {"in":"INR","us":"USD","gb":"GBP","ca":"CAD","au":"AUD","nz":"NZD","sg":"SGD","za":"ZAR",
            "ch":"CHF","br":"BRL","mx":"MXN","pl":"PLN"}  # others use EUR
ALIASES = {"postgres":"postgresql","k8s":"kubernetes","js":"javascript","ml":"machine learning",
           "amazon web services":"aws","sklearn":"scikit-learn","ms excel":"excel"}

def dedupe(jobs: list[dict]) -> list[dict]:
    """Keep one posting per Adzuna id, or per title/company/place/url."""
    seen = {}
    for j in jobs:
        parts = [j.get("title"), (j.get("company") or {}).get("display_name"),
                 (j.get("location") or {}).get("display_name"), j.get("redirect_url")]
        key = str(j.get("id") or "|".join(re.sub(r"\W+", "", str(p).lower()) for p in parts))
        seen.setdefault(key, {**j, "id": key})
    return list(seen.values())

def annual_salary(job: dict, currency: str) -> float | None:
    """Advertised salary as annual pay. Adzuna estimates are excluded."""
    if str(job.get("salary_is_predicted", "0")) == "1":
        return None
    values = [v for v in (job.get("salary_min"), job.get("salary_max")) if v and v > 0]
    if not values:
        return None
    pay = sum(values) / len(values)
    hourly_max, annual_min = (3000, 100000) if currency == "INR" else (500, 12000)
    if pay <= hourly_max:
        return pay * 2080
    return pay * 12 if pay < annual_min else pay

def fx_rate(source: str, target: str) -> float | None:
    try:
        r = requests.get("https://api.frankfurter.app/latest", params={"from": source, "to": target}, timeout=10)
        return r.json()["rates"][target]
    except (requests.RequestException, ValueError, KeyError):
        return None

def confidence(n: int, completeness: float = 1.0) -> str:
    """High: 50+ postings and 40%+ complete. Medium: 15+ and 15%+. Otherwise Low."""
    if n >= 50 and completeness >= 0.4:
        return "High"
    return "Medium" if n >= 15 and completeness >= 0.15 else "Low"

def analyse(jobs: list[dict], skills: dict[str, list[str]], country: str, wanted: str) -> dict:
    """skills maps the id of each relevant posting to its skills."""
    jobs = [j for j in jobs if j["id"] in skills]
    total, source = len(jobs), CURRENCY.get(country, "EUR")
    rate = 1.0 if wanted in ("", source) else fx_rate(source, wanted)
    currency = wanted if rate and wanted else source
    pay = [p * (rate or 1) for j in jobs if (p := annual_salary(j, source))]
    salary = None
    if pay:
        q = np.percentile(pay, [0, 25, 50, 75, 100])
        salary = dict(zip(["min", "p25", "median", "p75", "max"], (round(float(x)) for x in q)))
    counts = Counter()
    for found in skills.values():
        counts.update({ALIASES.get(s.strip().lower(), s.strip().lower()) for s in found if s.strip()})
    cutoff = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
    employers = Counter((j.get("company") or {}).get("display_name") or "Undisclosed" for j in jobs)
    return {
        "total": total, "companies": len(set(employers) - {"Undisclosed"}),
        "employers": employers.most_common(10),
        "titles": Counter(j.get("title", "") for j in jobs).most_common(10),
        "recent_14d": sum(j.get("created", "")[:10] >= cutoff for j in jobs),
        "dates": sorted(Counter(j.get("created", "")[:10] for j in jobs).items()),
        "salary": salary, "salaries": [round(p) for p in pay], "disclosed": len(pay),
        "disclosure_pct": round(100 * len(pay) / total, 1) if total else 0,
        "currency": currency, "period": "annual",
        "skills": [{"skill": s, "postings": c, "pct": round(100 * c / total, 1)} for s, c in counts.most_common(15)],
    }

def to_markdown(b: dict) -> str:
    notes = "\n".join(f"- **{k.replace('_', ' ').capitalize()}:** {v}" for k, v in b["run_notes"].items())
    insights = "\n".join(f"- **{i['area']}** ({i['confidence']}, {i['postings']} postings): {i['finding']} "
                         f"_{i['justification']}_" for i in b["insights"])
    return (f"# Talent market brief\n\n{b['summary']}\n\n## Insights\n{insights}\n\n## Recommendations\n"
            f"- Title: {b['suggested_title']}\n- Salary band: {b['salary_band']}\n"
            f"- Lead skills: {', '.join(b['top_skills'])}\n- Strategy: {b['strategy']}\n\n"
            f"## Hiring outlook: {b['outlook']}\n{b['outlook_reason']}\n\n## Run notes\n{notes}\n")
