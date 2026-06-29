"""Screener: uses OpenAI GPT-4o-mini with few-shot prompting to generate structured candidate assessments."""

import json
import logging
import re
import time
from pathlib import Path

from openai import OpenAI, RateLimitError, APIError, APIConnectionError

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class ScreeningError(Exception):
    """Raised when screening fails after all retries."""
    pass


def _load_system_prompt() -> str:
    """Load screening system prompt from file."""
    path = PROMPTS_DIR / "system_prompt.txt"
    return path.read_text(encoding="utf-8").strip()


def _load_few_shot_examples() -> list[dict]:
    """Load few-shot examples from JSON file."""
    path = PROMPTS_DIR / "few_shot_examples.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _build_messages(resume_text: str, job_description: str) -> list[dict]:
    """Build the full message list including system prompt, few-shot examples, and current candidate."""
    system_prompt = _load_system_prompt()
    few_shot = _load_few_shot_examples()

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(few_shot)
    messages.append({
        "role": "user",
        "content": (
            f"RESUME:\n{resume_text[:4000]}\n\n"
            f"JOB DESCRIPTION:\n{job_description[:2000]}"
        ),
    })
    return messages


def _parse_screening_response(raw: str) -> dict:
    """Parse and validate the JSON response from the screening LLM."""
    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?\n?", "", raw).rstrip("` \n").strip()
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ScreeningError(f"LLM returned invalid JSON: {e}\nRaw: {raw[:500]}") from e

    required_keys = {
        "fit_score", "summary", "strengths", "gaps",
        "recommendation", "matched_skills", "missing_skills"
    }
    missing = required_keys - set(result.keys())
    if missing:
        raise ScreeningError(f"Response missing required fields: {missing}")

    valid_recs = {"Strong Yes", "Yes", "Maybe", "No"}
    if result["recommendation"] not in valid_recs:
        result["recommendation"] = "Maybe"  # Safe fallback

    result["fit_score"] = max(0, min(100, int(result["fit_score"])))
    return result


def screen_candidate(
    resume_text: str,
    job_description: str,
    client: OpenAI,
    model: str = "gpt-4o-mini",
    max_retries: int = 3,
) -> dict:
    """Screen a candidate against a job description; returns structured assessment dict with retry logic."""
    messages = _build_messages(resume_text, job_description)
    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content.strip()
            return _parse_screening_response(raw)

        except (RateLimitError, APIConnectionError) as e:
            last_error = e
            wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
            logger.warning(f"API transient error on attempt {attempt + 1}: {e}. Retrying in {wait}s.")
            time.sleep(wait)

        except APIError as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise ScreeningError(f"OpenAI API error after {max_retries} attempts: {e}") from e

        except ScreeningError:
            raise

        except Exception as e:
            raise ScreeningError(f"Unexpected screening error: {e}") from e

    raise ScreeningError(f"Screening failed after {max_retries} attempts: {last_error}")
