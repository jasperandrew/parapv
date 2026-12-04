"""Provider-agnostic LLM access for the pilot.

Structure adapted from another project's llm.py: per-provider query functions, a
MODELS list, and a dispatch. This version is text + JSON-output oriented (the pilot
needs structured JSON), and reads keys from the environment (.env supported) rather
than a checked-in keys module.

Add a provider by writing a `query_<name>_json` function and registering it in
DEFAULT_MODEL_IDS + the dispatch in query_json().
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

# Load keys from a project-root .env if present (OPENAI_API_KEY, GOOGLE_API_KEY/GEMINI_API_KEY).
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

# Default concrete model id per provider key. Override per call via model_id=.
DEFAULT_MODEL_IDS = {
    "gpt": "gpt-5.4-mini-2026-03-17",
    "gemini": "gemini-2.5-flash",
}
MODELS = list(DEFAULT_MODEL_IDS)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_json(text: str) -> dict:
    """Parse a JSON object from a model response, tolerating ```json fences."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


def _schema_hint(schema: dict) -> str:
    return (
        "\n\nReturn ONLY a JSON object that conforms to this JSON Schema. "
        "Do not include any prose, markdown, or code fences outside the JSON.\n"
        + json.dumps(schema)
    )


# --------------------------------------------------------------------------- #
# OpenAI GPT
# --------------------------------------------------------------------------- #
_gpt_client = None


def _gpt():
    global _gpt_client
    if _gpt_client is None:
        import openai
        _gpt_client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _gpt_client


def _gpt_text(resp) -> str:
    text = getattr(resp, "output_text", None)
    if text:
        return text
    for item in resp.output:
        if item.type == "message":
            return item.content[0].text
    raise ValueError("GPT error: no message in response output.")


def query_gpt_json(system: str, user: str, schema: dict, model_id: str) -> dict:
    client = _gpt()
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user + _schema_hint(schema)},
    ]
    try:
        resp = client.responses.create(
            model=model_id,
            input=msgs,
            text={"format": {"type": "json_schema", "name": "response",
                             "schema": schema, "strict": True}},
        )
    except Exception:
        # Fall back to prompt-only JSON if the structured-output param shape differs
        # across SDK versions; the schema is still embedded in the user message.
        resp = client.responses.create(model=model_id, input=msgs)
    return _parse_json(_gpt_text(resp))


# --------------------------------------------------------------------------- #
# Google Gemini (google-genai SDK)
# --------------------------------------------------------------------------- #
_gemini_client = None


def _gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(
            api_key=os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"])
    return _gemini_client


def query_gemini_json(system: str, user: str, schema: dict, model_id: str) -> dict:
    from google.genai import types
    resp = _gemini().models.generate_content(
        model=model_id,
        contents=user + _schema_hint(schema),
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
        ),
    )
    return _parse_json(resp.text)


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def query_json(system: str, user: str, schema: dict,
               model: str = "gpt", model_id: str | None = None) -> dict:
    """Return a parsed JSON object from `model` (a provider key in MODELS)."""
    mid = model_id or DEFAULT_MODEL_IDS.get(model)
    if model == "gpt":
        return query_gpt_json(system, user, schema, mid)
    if model == "gemini":
        return query_gemini_json(system, user, schema, mid)
    raise ValueError(f"Invalid model string ({model}). Options: {MODELS}")
