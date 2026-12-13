"""Typed graph state and Pydantic schemas."""
from typing import Literal, TypedDict
from pydantic import BaseModel, Field

class State(TypedDict, total=False):
    job_role: str; location: str; seniority: str; employment_type: str
    work_mode: str; currency: str; user_requirements: str
    country: str  # Adzuna country code
    original_request: str
    clarification_questions: list; clarification_answers: list
    is_request_clear: bool; clarify_rounds: int
    search_plan: dict; job_postings: list; unique_job_postings: list
    total_postings: int; retry_count: int
    analysis_results: dict; market_brief: dict
    errors: list; execution_status: str

class Clarity(BaseModel):
    is_clear: bool
    questions: list[str] = Field(default_factory=list, max_length=3)
    job_role: str
    location: str
    country: Literal["at","au","be","br","ca","ch","de","es","fr","gb","in","it","mx","nl","nz","pl","sg","us","za"]

class Plan(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=5)
    location: str = Field(description="City or state; empty for whole country")
    max_days_old: int = Field(ge=7, le=180)

class Posting(BaseModel):
    id: str
    relevant: bool
    skills: list[str]

class Batch(BaseModel):
    postings: list[Posting]

class Narrative(BaseModel):
    summary: str = Field(description="2-3 sentences")
    suggested_title: str
    strategy: str
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str

class Insight(BaseModel):
    area: str
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    justification: str
    postings: int

class Brief(Narrative):
    insights: list[Insight]
    salary_band: str
    top_skills: list[str]
    run_notes: dict
