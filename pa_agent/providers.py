"""Model providers.

The agent's tools, prompt, and guardrails are the same for every model. This
module adds an adapter for any OpenAI-compatible API, which covers:

  gemini   Google Gemini (free tier available)   needs GEMINI_API_KEY
  groq     Groq, open-source models (free tier)  needs GROQ_API_KEY
  ollama   models running on your own computer   no key needed

Pick one with PA_AGENT_PROVIDER, and optionally a model with PA_AGENT_MODEL.
"anthropic" (Claude) is handled by agent.LLMAgent.
"""
from __future__ import annotations

import json
import os
import time

from .agent import SYSTEM_PROMPT, TOOLS, ToolBox, tool_result_json

PRESETS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-flash-latest"},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "llama3.1"},
}


def openai_tools() -> list[dict]:
    """Convert our tool definitions to the OpenAI function-calling format."""
    out = []
    for t in TOOLS:
        fn = {"name": t["name"], "description": t["description"]}
        if t["input_schema"].get("properties"):  # some providers reject empty parameter objects
            fn["parameters"] = t["input_schema"]
        out.append({"type": "function", "function": fn})
    return out


class QuotaExhausted(Exception):
    """The provider's DAILY quota is used up; retrying today is pointless."""


def _is_daily_quota(e: Exception) -> bool:
    text = str(e).lower()
    return any(k in text for k in ("perday", "per day", "daily", "per_day"))


def _is_malformed_tool_call(e: Exception) -> bool:
    """A 400 caused by the model emitting a broken tool call (bad name or arguments); a retry often fixes it."""
    if getattr(e, "status_code", None) != 400:
        return False
    text = str(e).lower()
    return any(k in text for k in ("tool call", "tool_call", "tool_use_failed", "malformed", "function call",
                                   "failed to call a function", "not in request.tools"))


def _is_rate_limit(e: Exception) -> bool:
    code = getattr(e, "status_code", None)
    return code in (429, 500, 502, 503, 504) or "RateLimit" in type(e).__name__


class OpenAICompatAgent:
    mode = "llm"

    def __init__(self, provider: str = "gemini", client=None, model: str | None = None,
                 max_turns: int = 6, max_retries: int = 8):
        if provider not in PRESETS:
            raise ValueError(f"Unknown provider '{provider}'. Choose from {sorted(PRESETS)} or anthropic")
        preset = PRESETS[provider]
        self.provider = provider
        self.model = (model or os.environ.get(f"PA_AGENT_MODEL_{provider.upper()}")
                      or os.environ.get("PA_AGENT_MODEL") or preset["model"])
        if client is None:
            from openai import OpenAI  # imported lazily so offline mode needs no SDK
            key = os.environ.get(preset["key_env"], "") if preset["key_env"] else "not-needed"
            if not key:
                raise RuntimeError(f"Set {preset['key_env']} to use the {provider} provider")
            client = OpenAI(api_key=key, base_url=preset["base_url"])
        self.client, self.max_turns, self.max_retries = client, max_turns, max_retries
        self.tools = openai_tools()
        # Lower reasoning effort = fewer tokens and faster runs. Gemini's OpenAI-compatible API accepts it.
        default_effort = "low" if provider == "gemini" else ""
        self.reasoning_effort = os.environ.get("PA_AGENT_REASONING_EFFORT", default_effort).strip() or None

    def _create(self, messages: list[dict]):
        """Call the model, waiting and retrying when a free tier's rate limit is hit."""
        bad_call_retried = False
        gap = float(os.environ.get("PA_AGENT_MIN_INTERVAL", "6"))  # pace calls to stay under free-tier limits
        for attempt in range(self.max_retries):
            wait = gap - (time.monotonic() - getattr(self, "_last_call", 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
                return self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=self.tools, tool_choice="auto", **extra)
            except Exception as e:
                if getattr(e, "status_code", None) == 429 and _is_daily_quota(e):
                    raise QuotaExhausted(str(e)) from e
                if _is_malformed_tool_call(e) and not bad_call_retried:
                    bad_call_retried = True  # retry a broken tool call once; a second failure becomes an agent error
                    continue
                if not _is_rate_limit(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(90, 10 * 2 ** attempt))

    def run(self, toolbox: ToolBox) -> tuple[dict | None, dict]:
        req = {k: v for k, v in toolbox.request.items() if k != "case_id"}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Review this prior authorization request and submit your findings.\n\n"
                                        f"```json\n{json.dumps(req, indent=2)}\n```"},
        ]
        usage = {"input_tokens": 0, "output_tokens": 0, "turns": 0, "provider": self.provider, "model": self.model,
                 "turn_log": []}  # per turn: which tools the model called and what the turn cost
        for _ in range(self.max_turns):
            resp = self._create(messages)
            usage["turns"] += 1
            u = getattr(resp, "usage", None)
            usage["input_tokens"] += getattr(u, "prompt_tokens", 0) or 0
            usage["output_tokens"] += getattr(u, "completion_tokens", 0) or 0
            msg = resp.choices[0].message
            usage["turn_log"].append({"turn": usage["turns"],
                                      "tools": [c.function.name for c in (getattr(msg, "tool_calls", None) or [])],
                                      "in": getattr(u, "prompt_tokens", 0) or 0,
                                      "out": getattr(u, "completion_tokens", 0) or 0})
            # Send the assistant turn back as returned; this keeps provider extras
            # (e.g. Gemini's thought signatures) that multi-turn tool use needs.
            messages.append(msg.model_dump(exclude_none=True) if hasattr(msg, "model_dump") else dict(msg))
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                messages.append({"role": "user", "content": "Please finish by calling submit_findings."})
                continue
            findings = None
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                if name == "submit_findings":
                    findings = args if isinstance(args, dict) else {"_unparseable": call.function.arguments}
                    out = {"status": "received"}
                elif args is None:
                    out = {"error": "arguments were not valid JSON"}
                else:
                    try:
                        out = toolbox.call(name, args)
                    except Exception as e:  # tool errors go back to the model
                        out = {"error": str(e)}
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": tool_result_json(name, out)})
            if findings is not None:
                return findings, usage
        return None, usage
