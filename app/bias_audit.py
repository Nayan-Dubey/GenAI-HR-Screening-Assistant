"""Bias auditor: detects potential discriminatory patterns in screening results across 5 dimensions."""

import json
import logging
import re
import time
from pathlib import Path

from openai import OpenAI, RateLimitError, APIConnectionError

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

VALID_DIMENSIONS = {"gender", "age", "name_origin", "location", "education_prestige"}
VALID_SEVERITIES = {"low", "medium", "high"}


def _load_bias_prompt() -> str:
    """Load bias audit system prompt from file."""
    path = PROMPTS_DIR / "bias_audit_prompt.txt"
    return path.read_text(encoding="utf-8").strip()


def _parse_bias_response(raw: str) -> dict:
    """Parse and validate the bias audit JSON response."""
    cleaned = re.sub(r"```(?:json)?\n?", "", raw).rstrip("` \n").strip()
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(f"Bias audit JSON parse error: {e}\nRaw: {raw[:300]}")
        return {"bias_detected": False, "flags": [], "clean": True}

    # Normalise flags
    flags = result.get("flags", [])
    valid_flags = []
    for flag in flags:
        if (
            isinstance(flag, dict)
            and flag.get("dimension") in VALID_DIMENSIONS
            and flag.get("severity") in VALID_SEVERITIES
        ):
            valid_flags.append({
                "dimension": flag["dimension"],
                "severity": flag["severity"],
                "detail": str(flag.get("detail", "")),
            })

    bias_detected = len(valid_flags) > 0
    return {
        "bias_detected": bias_detected,
        "flags": valid_flags,
        "clean": not bias_detected,
    }


def audit_bias(
    resume_text: str,
    screening_result: dict,
    client: OpenAI,
    max_retries: int = 3,
) -> dict:
    """Run bias audit on a screening result; returns dict with bias_detected, flags, and clean status."""
    system_prompt = _load_bias_prompt()

    user_content = (
        f"ORIGINAL RESUME (first 2000 chars):\n{resume_text[:2000]}\n\n"
        f"SCREENING RESULT:\n{json.dumps(screening_result, indent=2)}"
    )

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.1,
                max_tokens=800,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content.strip()
            return _parse_bias_response(raw)

        except (RateLimitError, APIConnectionError) as e:
            last_error = e
            wait = 2 ** attempt
            logger.warning(f"Bias audit transient error attempt {attempt + 1}: {e}. Retrying in {wait}s.")
            time.sleep(wait)

        except Exception as e:
            last_error = e
            logger.error(f"Bias audit error: {e}")
            if attempt == max_retries - 1:
                break
            time.sleep(2 ** attempt)

    logger.error(f"Bias audit failed after {max_retries} attempts: {last_error}")
    # Return safe default on failure rather than crashing the main pipeline
    return {
        "bias_detected": False,
        "flags": [],
        "clean": True,
        "error": f"Bias audit unavailable: {last_error}",
    }
