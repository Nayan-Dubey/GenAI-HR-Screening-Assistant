"""FastAPI backend for the GenAI HR Screening Assistant."""

import logging
import os
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, Field

from app.bias_audit import audit_bias
from app.embedder import batch_similarity, compute_similarity
from app.parser import ResumeParseError, parse_resume
from app.screener import ScreeningError, screen_candidate

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="GenAI HR Screening Assistant",
    description="AI-powered resume screening with bias detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ScreenRequest(BaseModel):
    """Request schema for single candidate screening."""
    resume_text: str = Field(..., min_length=50, description="Raw resume text")
    job_description: str = Field(..., min_length=20, description="Job description text")
    include_bias_audit: bool = Field(True, description="Whether to run bias detection")
    model: str = Field("gpt-4o-mini", description="OpenAI model to use")
    openai_api_key: Optional[str] = Field(None, description="Override API key (from UI)")


class BatchResumeItem(BaseModel):
    """Single resume item in a batch request."""
    resume_text: str
    candidate_name: Optional[str] = None


class BatchRequest(BaseModel):
    """Request schema for batch screening multiple resumes against one JD."""
    resumes: list[BatchResumeItem] = Field(..., min_length=1, max_length=10)
    job_description: str = Field(..., min_length=20)
    include_bias_audit: bool = Field(True)
    model: str = Field("gpt-4o-mini")
    openai_api_key: Optional[str] = Field(None)


class BiasFlag(BaseModel):
    """Single bias flag from the audit."""
    dimension: str
    severity: str
    detail: str


class BiasAuditResult(BaseModel):
    """Bias audit output schema."""
    bias_detected: bool
    flags: list[BiasFlag]
    clean: bool


class ScreeningResult(BaseModel):
    """Full screening response schema."""
    fit_score: int
    similarity_score: float
    screening_result: dict
    bias_audit: Optional[dict] = None
    parsed_resume: dict
    processing_time_ms: int


class BatchCandidateResult(BaseModel):
    """Single candidate result within a batch response."""
    candidate_name: Optional[str]
    fit_score: int
    similarity_score: float
    recommendation: str
    bias_clean: Optional[bool]
    screening_result: dict


class BatchResponse(BaseModel):
    """Batch screening response schema."""
    results: list[BatchCandidateResult]
    total_processed: int
    processing_time_ms: int


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_client(api_key_override: Optional[str] = None) -> OpenAI:
    """Create OpenAI client using provided key or environment variable."""
    key = api_key_override or os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY env var or provide it in the request.",
        )
    return OpenAI(api_key=key)


def _run_screening_pipeline(
    resume_text: str,
    job_description: str,
    include_bias_audit: bool,
    model: str,
    client: OpenAI,
    pdf_bytes: Optional[bytes] = None,
) -> dict:
    """Run the full screening pipeline: parse → embed → screen → audit; returns result dict."""
    start = time.time()

    # 1. Parse resume
    try:
        parsed = parse_resume(resume_text, pdf_bytes, client)
    except ResumeParseError as e:
        raise HTTPException(status_code=422, detail=f"Resume parse error: {e}")

    resume_for_processing = parsed.get("_raw_text", resume_text)

    # 2. Compute semantic similarity
    try:
        similarity = compute_similarity(resume_for_processing, job_description)
    except Exception as e:
        logger.warning(f"Similarity computation failed: {e}. Using 0.0.")
        similarity = 0.0

    # 3. Screen candidate
    try:
        result = screen_candidate(resume_for_processing, job_description, client, model=model)
    except ScreeningError as e:
        raise HTTPException(status_code=502, detail=f"Screening failed: {e}")

    # 4. Bias audit (optional)
    bias_result = None
    if include_bias_audit:
        bias_result = audit_bias(resume_for_processing, result, client)

    elapsed_ms = int((time.time() - start) * 1000)

    # Remove internal key before returning
    parsed_clean = {k: v for k, v in parsed.items() if not k.startswith("_")}

    return {
        "fit_score": result["fit_score"],
        "similarity_score": similarity,
        "screening_result": result,
        "bias_audit": bias_result,
        "parsed_resume": parsed_clean,
        "processing_time_ms": elapsed_ms,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Infra"])
def health_check():
    """Return service health status for Render health checks."""
    return {"status": "ok", "service": "genai-hr-screening"}


@app.post("/screen", response_model=ScreeningResult, tags=["Screening"])
def screen(body: ScreenRequest):
    """Screen a single candidate from raw resume text against a job description."""
    client = _get_client(body.openai_api_key)
    return _run_screening_pipeline(
        resume_text=body.resume_text,
        job_description=body.job_description,
        include_bias_audit=body.include_bias_audit,
        model=body.model,
        client=client,
    )


@app.post("/screen/upload", response_model=ScreeningResult, tags=["Screening"])
async def screen_upload(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    include_bias_audit: bool = Form(True),
    model: str = Form("gpt-4o-mini"),
    openai_api_key: Optional[str] = Form(None),
):
    """Screen a candidate from a PDF file upload + job description form fields."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(status_code=413, detail="PDF file exceeds 10 MB limit.")

    client = _get_client(openai_api_key)
    return _run_screening_pipeline(
        resume_text="",
        job_description=job_description,
        include_bias_audit=include_bias_audit,
        model=model,
        client=client,
        pdf_bytes=pdf_bytes,
    )


@app.post("/batch", response_model=BatchResponse, tags=["Screening"])
def batch_screen(body: BatchRequest):
    """Screen multiple resumes (up to 10) against a single job description."""
    client = _get_client(body.openai_api_key)
    start = time.time()

    # Compute all similarities in one batch for efficiency
    resume_texts = [item.resume_text for item in body.resumes]
    try:
        similarity_results = batch_similarity(resume_texts, body.job_description)
    except Exception as e:
        logger.warning(f"Batch similarity failed: {e}. Using zeros.")
        similarity_results = [{"index": i, "similarity_score": 0.0} for i in range(len(body.resumes))]

    sim_map = {r["index"]: r["similarity_score"] for r in similarity_results}
    results = []

    for i, item in enumerate(body.resumes):
        try:
            parsed = parse_resume(item.resume_text, None, client)
            resume_clean = parsed.get("_raw_text", item.resume_text)

            screening = screen_candidate(resume_clean, body.job_description, client, model=body.model)

            bias_result = None
            if body.include_bias_audit:
                bias_result = audit_bias(resume_clean, screening, client)

            name = item.candidate_name or parsed.get("name") or f"Candidate {i + 1}"
            results.append(BatchCandidateResult(
                candidate_name=name,
                fit_score=screening["fit_score"],
                similarity_score=sim_map.get(i, 0.0),
                recommendation=screening["recommendation"],
                bias_clean=bias_result.get("clean") if bias_result else None,
                screening_result=screening,
            ))
        except (ResumeParseError, ScreeningError, HTTPException) as e:
            logger.error(f"Batch item {i} failed: {e}")
            results.append(BatchCandidateResult(
                candidate_name=item.candidate_name or f"Candidate {i + 1}",
                fit_score=0,
                similarity_score=sim_map.get(i, 0.0),
                recommendation="No",
                bias_clean=None,
                screening_result={"error": str(e)},
            ))

    elapsed_ms = int((time.time() - start) * 1000)
    return BatchResponse(
        results=results,
        total_processed=len(results),
        processing_time_ms=elapsed_ms,
    )
