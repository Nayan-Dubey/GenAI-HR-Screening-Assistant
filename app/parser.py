"""Resume parser: extracts structured data from PDF uploads or raw text using PyMuPDF, regex, and LLM."""

import re
import io
import json
import logging
from typing import Optional

import fitz  # PyMuPDF
from openai import OpenAI

logger = logging.getLogger(__name__)


class ResumeParseError(Exception):
    """Raised when resume parsing fails."""
    pass


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract plain text from a PDF file given as raw bytes."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        for page in doc:
            text_parts.append(page.get_text("text"))
        doc.close()
        full_text = "\n".join(text_parts).strip()
        if not full_text:
            raise ResumeParseError("PDF appears to be empty or contains only images.")
        return full_text
    except fitz.FileDataError as e:
        raise ResumeParseError(f"Invalid PDF file: {e}") from e
    except Exception as e:
        raise ResumeParseError(f"Failed to read PDF: {e}") from e


def _regex_extract_email(text: str) -> Optional[str]:
    """Extract first email address found in text using regex."""
    pattern = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    match = re.search(pattern, text)
    return match.group(0) if match else None


def _regex_extract_phone(text: str) -> Optional[str]:
    """Extract first phone number found in text using regex."""
    pattern = r"(\+?\d[\d\s\-().]{7,}\d)"
    match = re.search(pattern, text)
    return match.group(0).strip() if match else None


def parse_resume_with_llm(resume_text: str, client: OpenAI) -> dict:
    """Use OpenAI to extract all 15 structured fields from raw resume text."""
    system_prompt = """You are a resume parser. Extract structured information from the resume and return ONLY a valid JSON object with exactly these fields:

{
  "name": "Full Name or null",
  "email": "email@domain.com or null",
  "phone": "phone number or null",
  "location": "City, State/Country or null",
  "total_years_experience": <integer or null>,
  "current_role": "Most recent job title or null",
  "education": [{"degree": "...", "institution": "...", "year": <int or null>}],
  "skills": ["skill1", "skill2", ...],
  "work_experience": [{"company": "...", "role": "...", "duration": "...", "description": "..."}],
  "certifications": ["cert1", ...],
  "languages": ["English", ...],
  "projects": [{"name": "...", "description": "..."}],
  "summary": "Brief professional summary or null"
}

Rules:
- total_years_experience: calculate from work history if not stated explicitly
- skills: extract ALL technical and soft skills mentioned anywhere
- Return ONLY the JSON, no explanation, no markdown fences"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Parse this resume:\n\n{resume_text[:6000]}"},
            ],
            temperature=0.1,
            max_tokens=2000,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = re.sub(r"```(?:json)?\n?", "", raw).rstrip("` \n")
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ResumeParseError(f"LLM returned invalid JSON: {e}") from e
    except Exception as e:
        raise ResumeParseError(f"LLM parsing failed: {e}") from e


def parse_resume(
    resume_text: str,
    pdf_bytes: Optional[bytes],
    client: OpenAI,
) -> dict:
    """Parse a resume from either PDF bytes or raw text; returns structured dict with 15 fields."""
    if pdf_bytes:
        try:
            resume_text = extract_text_from_pdf(pdf_bytes)
        except ResumeParseError:
            raise
        except Exception as e:
            raise ResumeParseError(f"PDF extraction error: {e}") from e

    if not resume_text or len(resume_text.strip()) < 50:
        raise ResumeParseError("Resume text is too short to parse meaningfully.")

    # Pre-fill cheap regex fields to reduce LLM hallucination
    prefilled_email = _regex_extract_email(resume_text)
    prefilled_phone = _regex_extract_phone(resume_text)

    parsed = parse_resume_with_llm(resume_text, client)

    # Override with regex results if LLM missed them
    if not parsed.get("email") and prefilled_email:
        parsed["email"] = prefilled_email
    if not parsed.get("phone") and prefilled_phone:
        parsed["phone"] = prefilled_phone

    # Ensure all 15 fields exist (use None as default)
    defaults = {
        "name": None,
        "email": None,
        "phone": None,
        "location": None,
        "total_years_experience": None,
        "current_role": None,
        "education": [],
        "skills": [],
        "work_experience": [],
        "certifications": [],
        "languages": [],
        "projects": [],
        "summary": None,
    }
    for key, default in defaults.items():
        if key not in parsed:
            parsed[key] = default

    # Store original text for downstream processing
    parsed["_raw_text"] = resume_text
    return parsed
