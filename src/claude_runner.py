"""Subprocess wrapper for invoking Claude CLI as a reasoning engine."""
from __future__ import annotations

import json
import subprocess
from typing import Any

from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "opus-4-6"
DEFAULT_TIMEOUT = 120


def run_claude(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    cmd = [
        "claude",
        "--dangerously-skip-permissions",
        "--effort", "max",
        "--model", model,
        "-p", prompt,
    ]

    logger.info("claude_invoked", model=model, prompt_len=len(prompt))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        logger.error("claude_failed", returncode=result.returncode, stderr=result.stderr[:500])
        raise RuntimeError(f"Claude CLI exited with code {result.returncode}: {result.stderr[:500]}")

    raw = result.stdout.strip()
    return _parse_json_output(raw)


def _parse_json_output(raw: str) -> dict[str, Any]:
    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences if present
    for fence in ("```json", "```"):
        if fence in raw:
            start = raw.index(fence) + len(fence)
            end = raw.rindex("```")
            raw = raw[start:end].strip()
            break

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Find first { and last }
    first_brace = raw.find("{")
    last_brace = raw.rfind("}")
    if first_brace != -1 and last_brace != -1:
        try:
            return json.loads(raw[first_brace:last_brace + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse Claude output as JSON. Raw output (first 500 chars): {raw[:500]}")


def run_claude_with_retry(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = 1,
) -> dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(1 + max_retries):
        try:
            return run_claude(prompt, model=model, timeout=timeout)
        except (ValueError, RuntimeError) as e:
            last_error = e
            logger.warning("claude_retry", attempt=attempt + 1, error=str(e)[:200])

            if attempt < max_retries and isinstance(e, ValueError):
                prompt = (
                    f"Your previous response was not valid JSON. Error: {e}\n\n"
                    f"Please respond with ONLY valid JSON, no markdown or explanation.\n\n"
                    f"Original request:\n{prompt}"
                )

    raise last_error  # type: ignore[misc]
