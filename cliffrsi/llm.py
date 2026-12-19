"""Resilient multi-model LLM client with deterministic SQLite caching and token accounting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class LLMResponse:
    text: str
    thinking: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool
    model: str


class LLMClient:
    """Thread-safe multi-backend client supporting OpenAI-compatible (vLLM/Ollama/OpenAI) and Anthropic APIs."""

    DEFAULT_OPENAI_ENDPOINTS: Dict[str, List[str]] = {}

    def __init__(
        self,
        cache_path: Optional[str | Path] = None,
        use_cache: bool = True,
        timeout_s: float = 95.0,
        max_retries: int = 8,
        min_interval_s: float = 0.45,
        openai_endpoints: Optional[Dict[str, List[str] | str]] = None,
    ) -> None:
        self.openai_base_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
        self.openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip() or "EMPTY"
        self.api_key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY", "")
        raw_anth_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
        self.base_url = raw_anth_url or ("https://api.anthropic.com" if self.api_key else "")

        self.openai_endpoints: Dict[str, List[str]] = {
            k: list(v) for k, v in self.DEFAULT_OPENAI_ENDPOINTS.items()
        }
        env_ep = os.environ.get("CLIFFRSI_VLLM_ENDPOINTS", "").strip()
        if env_ep:
            parsed = json.loads(env_ep)
            for k, v in parsed.items():
                self.openai_endpoints[k] = [v] if isinstance(v, str) else list(v)
        if openai_endpoints:
            for k, v in openai_endpoints.items():
                self.openai_endpoints[k] = [v] if isinstance(v, str) else list(v)

        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s
        self.use_cache = use_cache
        self._ssl_ctx = ssl.create_default_context()
        self._db_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._rr_counter: Dict[str, int] = {}
        self._last_call_ts: Dict[str, float] = {}

        if cache_path is None:
            env_cache = os.environ.get("CLIFFRSI_CACHE_PATH", "").strip()
            if env_cache:
                cache_path = Path(env_cache)
            else:
                repo_root = Path(__file__).resolve().parent.parent
                legacy_cache = repo_root / "experiments" / "cache" / "llm_cache.sqlite"
                cache_path = legacy_cache if legacy_cache.exists() else (repo_root / ".cache" / "llm_cache.sqlite")
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._db_lock, sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    text TEXT NOT NULL,
                    thinking TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    latency_s REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _make_key(
        model: str,
        system: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        salt: str,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "system": system,
                "messages": messages,
                "temperature": round(temperature, 4),
                "max_tokens": max_tokens,
                "salt": salt,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        salt: str = "",
        bypass_cache: bool = False,
    ) -> LLMResponse:
        cache_key = self._make_key(model, system, messages, temperature, max_tokens, salt)
        if self.use_cache and not bypass_cache and temperature == 0.0:
            with self._db_lock, sqlite3.connect(self.cache_path) as conn:
                row = conn.execute(
                    "SELECT text, thinking, input_tokens, output_tokens, latency_s FROM llm_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            if row is not None:
                return LLMResponse(
                    text=row[0],
                    thinking=row[1],
                    input_tokens=int(row[2]),
                    output_tokens=int(row[3]),
                    latency_s=float(row[4]),
                    cached=True,
                    model=model,
                )

        resolved_oai = (
            self.openai_endpoints.get(model)
            or self.openai_endpoints.get("*")
            or ([self.openai_base_url] if self.openai_base_url and not model.startswith("claude-") else None)
        )
        if resolved_oai:
            return self._complete_openai(
                model=model,
                endpoints=resolved_oai,
                messages=messages,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                cache_key=cache_key,
                bypass_cache=bypass_cache,
            )

        if not self.base_url or not self.api_key:
            raise RuntimeError(
                f"No LLM endpoint configured for '{model}'. Set OPENAI_BASE_URL (and optional OPENAI_API_KEY), "
                f"CLIFFRSI_VLLM_ENDPOINTS, or ANTHROPIC_API_KEY."
            )

        req_body: Dict[str, Any] = {
            "model": model,
            "max_tokens": max(max_tokens, 512),
            "messages": messages,
        }
        if not model.startswith(("claude-", "gpt-")):
            req_body["temperature"] = temperature
        if system:
            req_body["system"] = system

        data = json.dumps(req_body).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            with self._rate_lock:
                prev_t = self._last_call_ts.get(model, 0.0)
                wait_s = self.min_interval_s - (time.time() - prev_t)
                if wait_s > 0:
                    time.sleep(wait_s)
                self._last_call_ts[model] = time.time()
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/v1/messages",
                    data=data,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, context=self._ssl_ctx, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                elapsed = time.time() - t0

                text_parts: List[str] = []
                thinking_parts: List[str] = []
                for blk in raw.get("content", []):
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(blk.get("text", ""))
                    elif btype == "thinking":
                        thinking_parts.append(blk.get("thinking", ""))

                text_out = "\n".join(p for p in text_parts if p).strip()
                thinking_out = "\n".join(p for p in thinking_parts if p).strip()
                usage = raw.get("usage", {})
                in_tok = int(usage.get("input_tokens", 0))
                out_tok = int(usage.get("output_tokens", 0))

                stop_reason = raw.get("stop_reason", "")
                if (not text_out or stop_reason == "max_tokens") and req_body["max_tokens"] < 9000 and attempt + 1 < self.max_retries:
                    req_body["max_tokens"] = min(int(req_body["max_tokens"] * 1.9), 9000)
                    data = json.dumps(req_body).encode("utf-8")
                    continue

                result = LLMResponse(
                    text=text_out,
                    thinking=thinking_out,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_s=elapsed,
                    cached=False,
                    model=model,
                )
                if self.use_cache and not bypass_cache and temperature == 0.0 and text_out:
                    with self._db_lock, sqlite3.connect(self.cache_path) as conn:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO llm_cache
                            (cache_key, model, text, thinking, input_tokens, output_tokens, latency_s, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (cache_key, model, text_out, thinking_out, in_tok, out_tok, elapsed, time.time()),
                        )
                        conn.commit()
                return result
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 400 and "temperature" in req_body:
                    req_body.pop("temperature", None)
                    data = json.dumps(req_body).encode("utf-8")
                    continue
                if exc.code == 429:
                    time.sleep(min(22.0, 2.5 * (1.7 ** attempt)))
                else:
                    time.sleep(min(12.0, 1.8 * (attempt + 1)))
            except Exception as exc:
                last_err = exc
                time.sleep(min(12.0, 1.8 * (attempt + 1)))

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts for {model}: {last_err}")

    def _complete_openai(
        self,
        model: str,
        endpoints: List[str],
        messages: List[Dict[str, Any]],
        system: str,
        temperature: float,
        max_tokens: int,
        cache_key: str,
        bypass_cache: bool,
    ) -> LLMResponse:
        oai_msgs: List[Dict[str, Any]] = []
        if system:
            oai_msgs.append({"role": "system", "content": system})
        for m in messages:
            oai_msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})

        char_total = sum(len(str(m.get("content", ""))) for m in oai_msgs)
        est_in_tokens = int(char_total / 2.8) + 96
        capped_max_tokens = min(max(max_tokens, 512), max(384, 19800 - est_in_tokens))

        template_kwargs: Dict[str, Any] = {}
        low_name = model.lower()
        if "qwen3" in low_name or "qwen4" in low_name:
            template_kwargs["enable_thinking"] = False

        req_body: Dict[str, Any] = {
            "model": model,
            "messages": oai_msgs,
            "temperature": temperature,
            "max_tokens": capped_max_tokens,
        }
        if "inkling" in low_name:
            req_body["reasoning_effort"] = "low"
        if template_kwargs:
            req_body["chat_template_kwargs"] = template_kwargs

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            with self._rate_lock:
                idx = self._rr_counter.get(model, 0)
                self._rr_counter[model] = idx + 1
            ep_base = endpoints[idx % len(endpoints)].rstrip("/")
            data = json.dumps(req_body).encode("utf-8")
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    f"{ep_base}/chat/completions",
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.openai_api_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, context=self._ssl_ctx, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                elapsed = time.time() - t0

                choice = (raw.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content_raw = (msg.get("content") or "").strip()
                thinking_out = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

                if "<think>" in content_raw and "</think>" in content_raw:
                    th_part, rest = content_raw.split("</think>", 1)
                    thinking_out = (thinking_out + "\n" + th_part.replace("<think>", "").strip()).strip()
                    content_raw = rest.strip()
                if "<|content_text|>" in content_raw:
                    parts = content_raw.split("<|content_text|>")
                    if "<|content_thinking|>" in parts[0]:
                        thinking_out = (thinking_out + "\n" + parts[0].split("<|content_thinking|>", 1)[-1].replace("<|end_message|>", "").strip()).strip()
                    content_raw = parts[-1].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()

                text_out = content_raw
                usage = raw.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens", 0))
                out_tok = int(usage.get("completion_tokens", 0))
                finish_reason = choice.get("finish_reason", "")

                if (not text_out or finish_reason == "length") and in_tok > 0 and attempt + 1 < self.max_retries:
                    headroom = min(8500, 20480 - in_tok - 64)
                    if headroom > req_body["max_tokens"] + 128:
                        req_body["max_tokens"] = min(int(req_body["max_tokens"] * 1.6), headroom)
                        continue

                result = LLMResponse(
                    text=text_out,
                    thinking=thinking_out,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_s=elapsed,
                    cached=False,
                    model=model,
                )
                if self.use_cache and not bypass_cache and temperature == 0.0 and text_out:
                    with self._db_lock, sqlite3.connect(self.cache_path) as conn:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO llm_cache
                            (cache_key, model, text, thinking, input_tokens, output_tokens, latency_s, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (cache_key, model, text_out, thinking_out, in_tok, out_tok, elapsed, time.time()),
                        )
                        conn.commit()
                return result
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body[:320]}")
                if exc.code == 400:
                    if "input_tokens" in err_body or "maximum context length" in err_body:
                        m_ctx = re.search(r"maximum context length is (\d+).*?(?:resulted in|at least) (\d+) input tokens", err_body, re.S)
                        if m_ctx:
                            max_ctx = int(m_ctx.group(1))
                            used_in = int(m_ctx.group(2))
                            if used_in >= max_ctx - 256 and len(req_body["messages"]) > 2:
                                # Trim middle history messages while keeping system + initial prompt + latest observation
                                keep_head = req_body["messages"][:2]
                                keep_tail = req_body["messages"][-2:] if len(req_body["messages"]) >= 4 else req_body["messages"][2:]
                                req_body["messages"] = keep_head + keep_tail
                                req_body["max_tokens"] = min(req_body["max_tokens"], 1024)
                                continue
                            new_max = max(128, max_ctx - used_in - 32)
                            if new_max < req_body["max_tokens"]:
                                req_body["max_tokens"] = new_max
                                continue
                    m_avail = re.search(r"\((\d+)\s*>\s*(\d+)\s*-\s*(\d+)\)", err_body)
                    if m_avail:
                        max_ctx = int(m_avail.group(2))
                        used_in = int(m_avail.group(3))
                        new_max = max(128, max_ctx - used_in - 32)
                        if new_max < req_body["max_tokens"]:
                            req_body["max_tokens"] = new_max
                            continue
                    if "chat_template_kwargs" in err_body and "chat_template_kwargs" in req_body:
                        req_body.pop("chat_template_kwargs", None)
                        continue
                time.sleep(min(6.0, 0.8 * (attempt + 1)))
            except Exception as exc:
                last_err = exc
                time.sleep(min(6.0, 0.8 * (attempt + 1)))

        raise RuntimeError(f"OpenAI vLLM call failed after {self.max_retries} attempts for {model}: {last_err}")


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from model output."""
    cleaned = text.strip()
    if "```" in cleaned:
        blocks = cleaned.split("```")
        for i in range(1, len(blocks), 2):
            candidate = blocks[i].strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise ValueError(f"Could not parse JSON object from output: {text[:240]}")


def extract_python_code(text: str) -> str:
    """Extract executable Python code block from model output."""
    cleaned = text.strip()
    if "```python" in cleaned:
        part = cleaned.split("```python", 1)[1].split("```", 1)[0]
        return part.strip()
    if "```py" in cleaned:
        part = cleaned.split("```py", 1)[1].split("```", 1)[0]
        return part.strip()
    if "```" in cleaned:
        part = cleaned.split("```", 1)[1].split("```", 1)[0]
        return part.strip()
    return cleaned
