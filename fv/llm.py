"""Model client: Gemini + Groq, JSON output, append-only cache, pacing and backoff.

Every call is cached in cache/calls.jsonl keyed by (role, tag, model, prompt hash).
Re-running a stage skips calls already in the cache, so an interrupted Colab run
resumes where it stopped. Token use per model per day is tracked in cache/usage.json
so a run pauses before it hits a daily cap instead of failing midway.
"""
import collections
import datetime
import hashlib
import json
import os
import re
import threading
import time


class QuotaExhausted(RuntimeError):
    pass


def extract_json(text):
    """Parse the first JSON object in text (handles ```json fences and chatter)."""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
            elif ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object found in response")


def _today_pacific():
    # Gemini daily quotas reset at midnight Pacific; close enough for Groq too.
    return (datetime.datetime.utcnow() - datetime.timedelta(hours=8)).strftime("%Y-%m-%d")


class Cache:
    def __init__(self, cache_dir):
        self.path = os.path.join(cache_dir, "calls.jsonl")
        self.usage_path = os.path.join(cache_dir, "usage.json")
        self.lock = threading.Lock()
        self.rows = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            r = json.loads(line)
                            self.rows[r["key"]] = r
                        except json.JSONDecodeError:
                            pass  # a half-written last line after a crash
        self.usage = {}
        if os.path.exists(self.usage_path):
            with open(self.usage_path) as f:
                self.usage = json.load(f)

    def get(self, key):
        return self.rows.get(key)

    def put(self, row):
        with self.lock:
            self.rows[row["key"]] = row
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def add_usage(self, model, tokens):
        with self.lock:
            day = self.usage.setdefault(_today_pacific(), {})
            u = day.setdefault(model, {"requests": 0, "tokens": 0})
            u["requests"] += 1
            u["tokens"] += tokens
            with open(self.usage_path, "w") as f:
                json.dump(self.usage, f, indent=1)

    def used_today(self, model):
        return self.usage.get(_today_pacific(), {}).get(model, {"requests": 0, "tokens": 0})


class Pacer:
    """Keeps a model under its requests/min and tokens/min limits (60 s sliding window)."""

    def __init__(self, rpm, tpm):
        self.rpm, self.tpm = rpm, tpm
        self.events = collections.deque()  # (time, tokens)

    def wait(self, est_tokens):
        while True:
            now = time.time()
            while self.events and now - self.events[0][0] > 60:
                self.events.popleft()
            n = len(self.events)
            toks = sum(t for _, t in self.events)
            if n < self.rpm * 0.9 and toks + est_tokens <= self.tpm * 0.9:
                return
            sleep = 60 - (now - self.events[0][0]) + 0.5 if self.events else 1
            time.sleep(max(0.5, sleep))

    def record(self, tokens):
        self.events.append((time.time(), tokens))


class Model:
    def __init__(self, role, spec, cache, fake=None):
        self.role, self.spec, self.cache, self.fake = role, dict(spec), cache, fake
        self.name = spec["name"]
        env = "GROQ_API_KEY" if spec.get("provider") == "groq" else "GEMINI_API_KEY"
        k = os.environ.get(env, "")
        # daily usage is counted per model AND per key, so switching to a teammate's key resets the count
        self.quota_id = f"{self.name}#{hashlib.sha256(k.encode()).hexdigest()[:6]}" if k else self.name
        if "gemma" in self.name.lower():  # Gemma on the Gemini API: no JSON mode, no system instruction
            self.spec.update(json_mode=False, system_in_user=True,
                             rpm=min(self.spec.get("rpm", 30), 30), tpm=min(self.spec.get("tpm", 16000), 16000))
        self.pacer = Pacer(spec.get("rpm", 10), spec.get("tpm", 100000))
        self._client = None

    # -- providers -------------------------------------------------------
    def _gemini(self, system, user, temperature):
        from google import genai
        from google.genai import types
        if self._client is None:
            self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        kw = {"temperature": temperature}
        if self.spec.get("json_mode"):
            kw["response_mime_type"] = "application/json"
        if self.spec.get("system_in_user"):
            contents = f"{system}\n\n{user}"
        else:
            contents = user
            kw["system_instruction"] = system
        r = self._client.models.generate_content(
            model=self.name, contents=contents, config=types.GenerateContentConfig(**kw))
        u = r.usage_metadata
        tin = (u.prompt_token_count or 0) if u else 0
        tout = ((u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)) if u else 0
        return r.text, tin, tout

    def _groq(self, system, user, temperature):
        from groq import Groq
        if self._client is None:
            self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
        kw = {"temperature": temperature}
        if self.spec.get("json_mode"):
            kw["response_format"] = {"type": "json_object"}
        if self.spec.get("reasoning_effort"):
            kw["reasoning_effort"] = self.spec["reasoning_effort"]
        r = self._client.chat.completions.create(
            model=self.name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kw)
        return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens

    # -- public ----------------------------------------------------------
    def call_json(self, tag, system, user, validate=None, temperature=None, max_tries=3):
        """Return (parsed_json, meta). meta: tokens_in, tokens_out, latency, calls, cached, error.

        validate(parsed) may raise ValueError; the message is sent back to the model for
        a retry (up to max_tries attempts). All attempts are cached and counted in cost.
        """
        temperature = self.spec.get("temperature", 0) if temperature is None else temperature
        meta = {"model": self.name, "tokens_in": 0, "tokens_out": 0, "latency": 0.0,
                "calls": 0, "cached": True, "error": None, "attempts": []}
        msg = user
        for attempt in range(max_tries):
            text, row = self._raw(tag, attempt, system, msg, temperature)
            meta["tokens_in"] += row["tokens_in"]
            meta["tokens_out"] += row["tokens_out"]
            meta["latency"] += row["latency"]
            meta["calls"] += 1
            meta["cached"] = meta["cached"] and row.get("_hit", False)
            try:
                parsed = extract_json(text)
                if validate:
                    validate(parsed)
                return parsed, meta
            except Exception as e:  # noqa: BLE001 - any parse/validation problem -> retry
                meta["attempts"].append(str(e)[:300])
                msg = (f"{user}\n\nYour previous answer was rejected: {e}\n"
                       "Return the corrected JSON only.")
        meta["error"] = meta["attempts"][-1]
        return None, meta

    def _raw(self, tag, attempt, system, user, temperature):
        h = hashlib.sha256(json.dumps([self.name, temperature, system, user]).encode()).hexdigest()[:16]
        key = f"{self.role}|{tag}|{attempt}|{h}"
        hit = self.cache.get(key)
        if hit:
            return hit["text"], dict(hit, _hit=True)
        est = (len(system) + len(user)) // 3 + 800
        used = self.cache.used_today(self.quota_id)
        if self.spec.get("tpd") and used["tokens"] + est > self.spec["tpd"] * 0.97:
            raise QuotaExhausted(f"{self.name}: daily token cap nearly reached "
                                 f"({used['tokens']}/{self.spec['tpd']}). Resume after the reset "
                                 "or switch to a teammate's key / the fallback model.")
        if self.spec.get("rpd") and used["requests"] + 1 > self.spec["rpd"] * 0.97:
            raise QuotaExhausted(f"{self.name}: daily request cap nearly reached "
                                 f"({used['requests']}/{self.spec['rpd']}).")
        delay = 5
        for i in range(7):
            self.pacer.wait(est)
            t0 = time.time()
            try:
                if self.fake is not None:
                    text, tin, tout = self.fake(self.role, tag, system, user)
                elif self.spec["provider"] == "gemini":
                    text, tin, tout = self._gemini(system, user, temperature)
                elif self.spec["provider"] == "groq":
                    text, tin, tout = self._groq(system, user, temperature)
                else:
                    raise ValueError(f"unknown provider {self.spec['provider']}")
                break
            except QuotaExhausted:
                raise
            except Exception as e:  # noqa: BLE001
                s = str(e)
                sl = s.lower()
                transient = any(k in sl for k in ("429", "resource_exhausted", "rate limit", "rate_limit",
                                                  "500", "502", "503", "504", "unavailable",
                                                  "overloaded", "timed out", "timeout", "connection"))
                if "per day" in sl or "perday" in sl:
                    raise QuotaExhausted(f"{self.name}: provider says the daily quota is used up: {s[:200]}")
                if not transient or i == 6:
                    raise
                print(f"  [{self.name}] transient error, retry in {delay}s: {s[:120]}")
                time.sleep(delay)
                delay = min(delay * 2, 120)
        lat = time.time() - t0
        self.pacer.record(tin + tout)
        self.cache.add_usage(self.quota_id, tin + tout)
        row = {"key": key, "role": self.role, "tag": tag, "attempt": attempt, "model": self.name,
               "temperature": temperature, "system": system, "user": user, "text": text,
               "tokens_in": tin, "tokens_out": tout, "latency": round(lat, 3),
               "ts": datetime.datetime.utcnow().isoformat(timespec="seconds")}
        self.cache.put(row)
        return text, row


def build_models(cfg, fake=None):
    cache = Cache(cfg["cache_dir"])
    return {role: Model(role, spec, cache, fake) for role, spec in cfg["models"].items()}, cache
