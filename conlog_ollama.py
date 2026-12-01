import json
import re
import time
from typing import Any, Dict, Optional, Set

import requests

from conlog_config import COUNTERFACTUAL_MODEL, OLLAMA_URL

# Models that do NOT support Ollama "format: json" parameter and need
# internal reasoning to produce valid JSON output.
# These models return empty responses when "format": "json" is forced.
MODELS_NEEDING_THINKING: Set[str] = {
        "gpt-oss:20b",
        "gemma4:e2b",
}

# Models that produce clean JSON reliably with "format: json".
MODELS_SUPPORTING_JSON_FORMAT: Set[str] = {
        "qwen3.6:35b-a3b-coding-nvfp4",
        "qwen3:32b",
        "llama3.1:8b",
}

# Retry configuration for models that may produce truncated or empty responses
GENERATION_MAX_RETRIES = 3
GENERATION_RETRY_DELAY_S = 2


def _is_truncated_json(raw_text: str) -> bool:
    """Detect if a JSON response was likely truncated mid-generation."""
    if not raw_text or not raw_text.strip():
        return False
    stripped = raw_text.strip()
    if not stripped.startswith("{"):
        return False
    try:
        json.loads(stripped)
        return False
    except json.JSONDecodeError as e:
        error_msg = str(e)
        if "Unterminated string" in error_msg:
            return True
        if "Expecting" in error_msg and len(stripped) > 50:
            return True
        if "Invalid control character" in error_msg:
            return True
        return False


def _needs_internal_thinking(model_name: str) -> bool:
    model_name = model_name or ""
    for known in MODELS_NEEDING_THINKING:
        if known in model_name:
            return True
    return False


def _needs_json_format_constraint(model_name: str) -> bool:
    model_name = model_name or ""
    for known in MODELS_SUPPORTING_JSON_FORMAT:
        if known in model_name:
            return True
    return False


def _prepare_prompt(prompt: str, model: Optional[str] = None) -> str:
    prompt = prompt or ""
    stripped = prompt.lstrip()
    if stripped.startswith("/no_think"):
        return prompt
    if _needs_internal_thinking(model or COUNTERFACTUAL_MODEL):
        return prompt
    return "/no_think\n" + prompt


def _unescape_json_string(value: str) -> str:
    try:
        return json.loads(f"{value}")
    except json.JSONDecodeError:
        return value.replace("\n", "\n").replace('\x22', '\x22').replace("\\\\", "\\")


def _extract_first(pattern: str, text: str) -> Optional[str]:
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        return None
    return match.group(1)


def _extract_json_from_response(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text or not raw_text.strip():
        return None
    s = raw_text.lstrip()
    if not s.startswith('{'):
        return None
    depth = 0
    last_valid = 0
    for i, c in enumerate(s):
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                last_valid = i + 1
    if last_valid > 0:
        try:
            return json.loads(s[:last_valid])
        except json.JSONDecodeError:
            pass
    return None


def _heuristic_parse(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    target = _extract_first(r'\"target_label\"\s*:\s*([01])', raw_text)
    counterfactual = _extract_first(
        r'\"counterfactual_text\"\s*:\s*\"(.*?)\"\s*,\s*\"target_label\"', raw_text,
    )
    edit_summary = _extract_first(
        r'\"edit_summary\"\s*:\s*\"(.*?)\"\s*,\s*\"preserved_entities\"', raw_text,
    )
    changed_failure = _extract_first(
        r'\"changed_failure_condition\"\s*:\s*\"(.*?)\"\s*[,}]', raw_text,
    )
    preserved_block = _extract_first(
        r'\"preserved_entities\"\s*:\s*\[(.*?)\]\s*(?:,|})', raw_text,
    )

    if target is None or counterfactual is None:
        return None

    preserved_entities = []
    if preserved_block:
        preserved_entities = re.findall(r'\"(.*?)\"', preserved_block, flags=re.DOTALL)

    return {
        "counterfactual_text": _unescape_json_string(counterfactual),
        "target_label": int(target),
        "edit_summary": _unescape_json_string(edit_summary or ""),
        "preserved_entities": [
            _unescape_json_string(item) for item in preserved_entities
        ],
        "changed_failure_condition": _unescape_json_string(changed_failure or ""),
    }


def _ollama_request(payload: Dict[str, Any], timeout: int) -> Optional[Dict[str, Any]]:
    """Send a single Ollama API request. Returns response body or None on failure."""
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.Timeout, requests.HTTPError, requests.RequestException, ValueError):
        return None


def generate_json_with_ollama(
    prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2200,
    timeout: int = 180,
) -> Dict[str, Any]:
    chosen_model = model or COUNTERFACTUAL_MODEL
    use_json_format = _needs_json_format_constraint(chosen_model)
    needs_thinking = _needs_internal_thinking(chosen_model)

    payload: Dict[str, Any] = {
        "model": chosen_model,
        "prompt": _prepare_prompt(prompt, model=chosen_model),
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max(max_tokens, 4096),
        },
    }
    if use_json_format:
        payload["format"] = "json"
    if not needs_thinking:
        payload["think"] = False

    start = time.time()
    result: Dict[str, Any] = {
        "api_success": False,
        "api_failed": True,
        "raw_response": "",
        "parsed_json": None,
        "parse_failed": False,
        "error_message": "",
        "latency_ms": None,
        "model": chosen_model,
    }

     # Warm up: lightweight call to pin model in GPU memory so the first
     # real generation doesn't return an empty/truncated response.
    try:
        _warmup = requests.post(
            OLLAMA_URL,
            json={
                "model": chosen_model,
                "prompt": "done",
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 3},
            },
            timeout=60,
        )
        if _warmup.status_code == 200:
            _ = _warmup.json().get("response", "")
    except Exception:
        pass    # warmup is best-effort


    last_error = ""
    for attempt in range(GENERATION_MAX_RETRIES):
        body = _ollama_request(payload, timeout)
        if body is None:
            last_error = f"API request failed (attempt {attempt + 1})"
            time.sleep(GENERATION_RETRY_DELAY_S * (attempt + 1))
            continue

        raw_text = body.get("response", "")
        result["latency_ms"] = round((time.time() - start) * 1000, 2)

        # Handle empty response with thinking block
        if not raw_text or not raw_text.strip():
            thinking = body.get("thinking", "")
            result["parse_failed"] = True
            if thinking and str(thinking).strip():
                preview = str(thinking).strip().replace("\n", " ")[:240]
                last_error = (
                    f"Empty response; model returned thinking instead. "
                    f"Preview: {preview}"
                )
                paragraphs = [
                    p.strip() for p in str(thinking).split("\n\n") if p.strip()
                ]
                if paragraphs:
                    raw_text = paragraphs[-1]
                    try:
                        parsed = json.loads(raw_text)
                        result["api_success"] = True
                        result["api_failed"] = False
                        result["parsed_json"] = parsed
                        result["parse_failed"] = False
                        result["error_message"] = "Recovered JSON from thinking block."
                        return result
                    except json.JSONDecodeError:
                        pass
            else:
                last_error = "Empty response text."
            # Retry on empty responses
            if attempt < GENERATION_MAX_RETRIES - 1:
                time.sleep(GENERATION_RETRY_DELAY_S * (attempt + 1))
                continue
            break

        # Try direct JSON parse
        try:
            parsed = json.loads(raw_text)
            result["api_success"] = True
            result["api_failed"] = False
            result["parsed_json"] = parsed
            result["raw_response"] = raw_text
            return result
        except json.JSONDecodeError as exc:
            # Check if truncated (retryable)
            if _is_truncated_json(raw_text) and attempt < GENERATION_MAX_RETRIES - 1:
                last_error = f"Truncated JSON (attempt {attempt + 1}): {exc}"
                time.sleep(GENERATION_RETRY_DELAY_S * (attempt + 1))
                continue
            # Try heuristic as fallback
            extracted = _extract_json_from_response(raw_text)
            if extracted is not None:
                result["api_success"] = True
                result["api_failed"] = False
                result["parsed_json"] = extracted
                result["error_message"] = "Trailing text recovery"
                return result

            heuristic = _heuristic_parse(raw_text)
            if heuristic is not None:
                result["api_success"] = True
                result["api_failed"] = False
                result["parsed_json"] = heuristic
                result["error_message"] = f"Heuristic recovery: {exc}"
                return result
            last_error = f"Invalid JSON: {exc}"
            if attempt < GENERATION_MAX_RETRIES - 1:
                time.sleep(GENERATION_RETRY_DELAY_S * (attempt + 1))
                continue
            break

    result["parse_failed"] = True
    result["error_message"] = last_error
    return result
