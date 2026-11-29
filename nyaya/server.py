"""HTTP service: re-ranking and full RAG answers, with metrics, logs and basic protection.

  pip install "axon-retrieval[server]"
  AXON_MODEL=lightonai/LateOn uvicorn nyaya.server:app --host 127.0.0.1 --port 8000

  POST /rerank {"query": "...", "documents": ["...", ...], "top_k": 10,
                "conditions": null, "method": "grouped", "explain": true}
  POST /ask    {"question": "...", "k": 5}      needs AXON_INDEX (built with `python -m nyaya.rag build`)
               and an OpenAI-compatible generator (NYAYA_LLM_BASE_URL, e.g. vLLM or SGLang)
  GET  /health   liveness: the process is up
  GET  /ready    readiness: model (and index, if configured) loaded; 503 until then
  GET  /metrics  Prometheus
  GET  /         a web page for asking questions (nyaya.webui); the user pastes their key into it.
                 Static and holds no data, so it needs no key itself. AXON_UI=0 turns it off.

Protection
  * AXON_API_KEY: when set, every request except /health and /ready must send
    `Authorization: Bearer <key>` (compared in constant time).
  * AXON_TENANT_KEYS="tenantA:keyA,tenantB:keyB": one key per tenant of a multi-tenant index
    (built with `--tenants`). The key decides the tenant; /ask only ever retrieves that tenant's
    documents, and the filter is applied inside retrieval, not in the prompt. A malformed list
    refuses every request instead of turning authentication off.
  * AXON_REQUIRE_AUTH=1: refuse every request (503) if no key is configured, so a deployment
    with a missing secret fails closed instead of running open. The Docker image sets it.
  * AXON_METRICS_KEY: when set, /metrics accepts only this key (give it to Prometheus, not to
    clients); otherwise /metrics is protected like every other route.
  * Each key setting can instead name a file, e.g. AXON_API_KEY_FILE=/run/secrets/axon_api_key
    (Docker or Kubernetes secrets), so keys never sit in the environment. The file is re-read
    when it changes, so keys rotate without a restart.
  * AXON_RATE_PER_MIN: requests per minute per client (default 120; 0 disables; /metrics exempt). A
    client is its tenant when tenant keys are used (so tenants behind one proxy address do not share
    a limit), otherwise its address. Keys must be at least 16 characters; `deploy/make-secrets.sh`
    makes 43-character random ones, which cannot be guessed whatever the request rate.
  * AXON_MAX_BODY_BYTES: largest request body accepted (default 16 MiB, enough for AXON_MAX_DOCS
    documents of AXON_MAX_CHARS); larger bodies, or bodies without a Content-Length, are refused
    before they are read.
  * AXON_MAX_INFLIGHT: /ask requests served at once (default 16); more get 503 at once instead of
    queueing without bound (back-pressure).
  * AXON_VERIFY=1: check every answer's claims against the passages they cite and withhold unsupported
    answers. AXON_VERIFY_METHOD=nli (default; AXON_VERIFY_MODEL, AXON_VERIFY_THRESHOLD,
    AXON_VERIFY_DEVICE) or llm (the generator judges each claim). Off by default: in round 7 the NLI
    check withheld more right answers than wrong ones.
  * AXON_HOPS=2 (default): a second retrieval step that follows documents named in the first
    passages (round 8: both gold paragraphs in the top 5 on HotpotQA 0.826 -> 0.882, +60 ms).
    AXON_HOPS=1 turns it off.
  * AXON_ECHO_FILTER=1 (default): withhold retrieved passages that restate the question, the usual
    shape of a planted document (round 9: false answers 17% -> 0% for that attack, exact match on
    clean questions 0.27 -> 0.26). AXON_ECHO_FILTER=0 turns it off.
  * AXON_EXPAND=bm25|append|replace: the LLM first writes what an answer would involve, and that is
    searched for too (nyaya.expand; for long, reasoning-heavy questions). One extra LLM call. Off by default.
  * AXON_FOLLOW_UPS=N: up to N LLM-written follow-up searches for questions that chain facts
    (nyaya.expand). Up to N extra LLM calls. Off (0) by default.
  * AXON_INJECTION_DETECTOR=classifier|llm: withhold passages a learned prompt-injection detector flags,
    as well as those the pattern scanner flags (nyaya.injection; AXON_INJECTION_MODEL,
    AXON_INJECTION_THRESHOLD, AXON_INJECTION_DEVICE, AXON_INJECTION_REVISION). Off here; the
    deployment (deploy/docker-compose.yml) turns the classifier on, as round 10 measured it.
  * AXON_DEVICE / AXON_VERIFY_DEVICE (e.g. cuda:0, cuda:1, cpu): where the retrieval model and the
    checker run. Keep them off the LLM server's GPU: sharing one 15 GB GPU caused out-of-memory errors.
  * Request sizes are capped (AXON_MAX_DOCS, AXON_MAX_CHARS) so one request cannot exhaust memory.
  * Metrics are labelled by route, never by the raw URL, so unknown paths cannot grow memory.
  * Binds to localhost by default; put it behind TLS before exposing it.

Operations
  * AXON_PRELOAD=1 (default) loads the model and index at start-up; /ready says when.
  * Every response carries X-Request-ID (taken from the request if it is a safe value, otherwise
    new), and one JSON log line per request records it with route, status, latency and tenant.
    Queries, documents and keys are never logged.
  * After `python -m nyaya.rag update`, the next /ask sees the new index; no restart.
"""
from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from .axon import METHODS, Axon
from .llm import CircuitOpen
from .metrics import REGISTRY

def _env_int(name: str, default: int) -> int:
    """An integer setting; a malformed value is a start-up error, not a failure on every request."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from None


MAX_DOCS = _env_int("AXON_MAX_DOCS", 500)
MAX_CHARS = _env_int("AXON_MAX_CHARS", 20000)
RATE = _env_int("AXON_RATE_PER_MIN", 120)
MAX_INFLIGHT = _env_int("AXON_MAX_INFLIGHT", 16)
MAX_BODY = _env_int("AXON_MAX_BODY_BYTES", 16 * 2 ** 20)
HOPS = _env_int("AXON_HOPS", 2)
FOLLOW_UPS = min(max(_env_int("AXON_FOLLOW_UPS", 0), 0), 3)
UI = {"/": "HTML", "/ui.js": "JS", "/ui.css": "CSS"}
UI_TYPES = {"HTML": "text/html; charset=utf-8", "JS": "text/javascript; charset=utf-8", "CSS": "text/css; charset=utf-8"}
ROUTES = {"/health", "/ready", "/metrics", "/rerank", "/ask", "/docs", "/openapi.json", *UI}
OPEN = {"/health", "/ready", *UI}                    # probes and the static page: no key needed, no data returned

REQS = REGISTRY.counter("axon_requests_total", "HTTP requests", ["path", "status"])
LAT = REGISTRY.histogram("axon_request_seconds", "HTTP request latency", ["path"])
DOCS = REGISTRY.histogram("axon_documents_per_request", "Documents per re-rank request", [],
                          buckets=(1, 5, 10, 25, 50, 100, 250, 500))
INFLIGHT = REGISTRY.counter("axon_ask_rejected_total", "/ask requests refused because the server was full")
_START = time.time()
_inflight = [0]
_inflight_lock = threading.Lock()


def _rss_bytes():
    with open("/proc/self/statm", encoding="ascii") as f:                      # Linux; elsewhere the sample is left out
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _index_value(fn):
    def read():
        rag = _state.get("rag")
        return None if rag is None else fn(rag)
    return read


REGISTRY.gauge("axon_ready", "1 once the model (and index, if configured) is loaded",
               fn=lambda: 1.0 if _state.get("ready") else 0.0)
REGISTRY.gauge("axon_injection_detector_loaded", "1 once the configured learned injection detector is loaded",
               fn=lambda: float("detector" in _state))
REGISTRY.gauge("axon_ask_inflight", "/ask requests being served now", fn=lambda: _inflight[0])
REGISTRY.gauge("axon_ask_capacity", "AXON_MAX_INFLIGHT", fn=lambda: MAX_INFLIGHT)
REGISTRY.gauge("axon_index_version", "Version of the index snapshot being served",
               fn=_index_value(lambda r: r.cfg.get("version", 0)))
REGISTRY.gauge("axon_index_live_chunks", "Searchable chunks in the served index", fn=_index_value(lambda r: r.store.n_live))
REGISTRY.gauge("axon_index_dead_chunks", "Deleted chunks awaiting `rag compact`",
               fn=_index_value(lambda r: len(r.store) - r.store.n_live))
REGISTRY.gauge("process_resident_memory_bytes", "Resident memory of the server process", fn=_rss_bytes)
REGISTRY.gauge("process_start_time_seconds", "Start time of the process (Unix seconds)", fn=lambda: _START)

class _StdoutHandler(logging.Handler):
    """One JSON object per line on whatever stdout is now (process managers may swap it)."""

    def emit(self, record):
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


log = logging.getLogger("axon.access")
if not log.handlers:
    log.addHandler(_StdoutHandler())
    log.setLevel(logging.INFO)
    log.propagate = False

@contextlib.asynccontextmanager
async def _lifespan(_app):
    if os.environ.get("AXON_PRELOAD", "1") == "1":
        threading.Thread(target=_preload, daemon=True).start()
    yield


app = FastAPI(title="Axon", version="1.0", lifespan=_lifespan)
_state: dict = {}
_load_lock = threading.Lock()
_hits: dict = defaultdict(deque)
_rate_lock = threading.Lock()
_ask_slots = threading.BoundedSemaphore(MAX_INFLIGHT)
_RID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def model() -> Axon:
    with _load_lock:                                # loaded once, shared by every method and by /ask
        if "axon" not in _state:
            _state["axon"] = Axon(os.environ.get("AXON_MODEL", "lightonai/LateOn"),
                                  device=os.environ.get("AXON_DEVICE") or None)
        return _state["axon"]


def pipeline():
    with _load_lock:
        if "rag" not in _state:
            idx = os.environ.get("AXON_INDEX")
            if not idx:
                raise HTTPException(503, "AXON_INDEX is not configured")
            from .rag import AxonRAG
            _state["rag"] = AxonRAG(idx, axon=_state.get("axon"))
            _state.setdefault("axon", _state["rag"].ax)
    rag = _state["rag"]
    rag.refresh_async()                             # picks up `rag update` / `rag compact`, never blocking a request
    return rag


def verifier():
    if os.environ.get("AXON_VERIFY") != "1":
        return None
    with _load_lock:
        if "verifier" not in _state:
            from .verify import DEFAULT_MODEL, LLMJudge, Verifier
            if os.environ.get("AXON_VERIFY_METHOD", "nli") == "llm":
                _state["verifier"] = LLMJudge()
            else:
                _state["verifier"] = Verifier(os.environ.get("AXON_VERIFY_MODEL", DEFAULT_MODEL),
                                              device=os.environ.get("AXON_VERIFY_DEVICE") or None,
                                              threshold=float(os.environ.get("AXON_VERIFY_THRESHOLD", "0.5")),
                                              revision=os.environ.get("AXON_VERIFY_REVISION") or None)
        return _state["verifier"]


def detector():
    kind = os.environ.get("AXON_INJECTION_DETECTOR", "")
    if kind not in ("classifier", "llm"):
        return None
    with _load_lock:
        if "detector" not in _state:
            from .injection import DEFAULT_MODEL, Classifier, LLMDetector
            _state["detector"] = LLMDetector() if kind == "llm" else Classifier(
                os.environ.get("AXON_INJECTION_MODEL", DEFAULT_MODEL), device=os.environ.get("AXON_INJECTION_DEVICE") or None,
                threshold=float(os.environ.get("AXON_INJECTION_THRESHOLD", "0.5")),
                revision=os.environ.get("AXON_INJECTION_REVISION") or None)   # None: the measured commit
        return _state["detector"]


def _preload():
    try:
        model()
        verifier()
        detector()
        if os.environ.get("AXON_INDEX"):
            pipeline()
        _state["ready"] = True
    except Exception as e:                          # stays not-ready; the reason is logged, not returned
        _state["load_error"] = type(e).__name__
        log.info(json.dumps({"event": "preload_failed", "error": type(e).__name__, "detail": _redact(str(e))[:300]}))




def _allowed(client: str) -> bool:
    """Sliding one-minute window of RATE requests per client."""
    if RATE <= 0:
        return True
    now = time.monotonic()
    with _rate_lock:
        q = _hits[client]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE:
            return False
        q.append(now)
        if len(_hits) > 100_000:                    # forget idle clients: the table cannot grow forever
            for c in [c for c, d in _hits.items() if not d or now - d[-1] > 60][:50_000]:
                _hits.pop(c, None)
        return True


def _identity(tenant, address: str) -> str:
    """Who a request is, for rate limiting: its tenant (verified by its key), else its address. Never
    the raw Authorization header: a client could vary it to escape the limit."""
    return f"tenant:{tenant}" if tenant is not None else f"ip:{address}"


_secret_cache: dict = {}


def _secret(name: str):
    """NAME from the environment, or the contents of the file NAME_FILE (cached until it changes).
    An unreadable file raises: a missing secret must never mean "no authentication"."""
    if os.environ.get(name):
        return os.environ[name]
    path = os.environ.get(name + "_FILE")
    if not path:
        return None
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if _secret_cache.get(name, (None,))[0] != key:
        with open(path, encoding="utf-8") as f:
            _secret_cache[name] = (key, f.read().strip())
    return _secret_cache[name][1] or None


def _tenant_keys():
    """[(tenant, key)], or None when AXON_TENANT_KEYS is set but malformed (then every request is
    refused: a typo in the key list must never turn authentication off)."""
    raw = (_secret("AXON_TENANT_KEYS") or "").replace("\n", ",").strip().strip(",")
    if not raw:
        return []
    pairs = []
    for entry in raw.split(","):
        t, sep, k = entry.partition(":")
        if not sep or not t.strip() or len(k.strip()) < 16:
            return None
        pairs.append((t.strip(), k.strip()))
    return pairs


MIN_KEY_CHARS = 16
_SECRET_VARS = ("AXON_API_KEY", "AXON_METRICS_KEY", "AXON_TENANT_KEYS", "NYAYA_LLM_API_KEY", "HF_TOKEN")
_SECRET_SHAPES = re.compile(r"(?i)(bearer\s+)\S+|\b(hf_|sk-|ghp_|github_pat_)[A-Za-z0-9_\-]{8,}|(://)[^/\s:@]+:[^/\s@]+@")


def _redact(text: str) -> str:
    """Error text for the log with every configured secret, and anything shaped like a token, removed:
    an exception message can quote a URL, a header or a key."""
    for name in _SECRET_VARS:
        value = None
        with contextlib.suppress(OSError):
            value = _secret(name)
        for part in re.split(r"[\s,:]+", value or ""):
            if len(part) >= 8:
                text = text.replace(part, "[redacted]")
    return _SECRET_SHAPES.sub(lambda m: (m.group(1) or m.group(2) or m.group(3)) + "[redacted]" + ("@" if m.group(3) else ""),
                              text)


def _bearer(header: str) -> bytes:
    """The Authorization header in canonical form: the scheme is case-insensitive (RFC 9110), the
    token is compared exactly."""
    scheme, _, token = header.strip().partition(" ")
    token = token.strip()
    return f"Bearer {token}".encode() if scheme.lower() == "bearer" and token else b""


def _authorize(raw: str, got: bytes):
    """(None, tenant) when the request may go on, else ((status, detail), None). Every configured key
    is compared, in constant time, whatever matches first. Keys shorter than 16 characters are
    refused as a misconfiguration: a short key could be guessed."""
    try:
        tenant_keys, key, metrics_key = _tenant_keys(), _secret("AXON_API_KEY"), _secret("AXON_METRICS_KEY")
    except OSError:
        return (503, "server misconfigured: a key file cannot be read"), None
    if any(k is not None and len(k) < MIN_KEY_CHARS for k in (key, metrics_key)):
        return (503, f"server misconfigured: keys need at least {MIN_KEY_CHARS} characters"), None
    if raw == "/metrics" and metrics_key:                  # least privilege: the scraper's key reads metrics only
        return (None if hmac.compare_digest(got, f"Bearer {metrics_key}".encode()) else (401, "unauthorized")), None
    if tenant_keys is None:
        return (503, "server misconfigured: AXON_TENANT_KEYS needs tenant:key pairs, keys of 16+ characters"), None
    if tenant_keys:
        match = None
        for tenant, k in tenant_keys:                      # check every key: timing reveals nothing
            if hmac.compare_digest(got, f"Bearer {k}".encode()):
                match = tenant
        return (None, match) if match is not None else ((401, "unauthorized"), None)
    if key:
        return (None if hmac.compare_digest(got, f"Bearer {key}".encode()) else (401, "unauthorized")), None
    if os.environ.get("AXON_REQUIRE_AUTH") == "1":         # deployments set this: no key configured = refuse
        return (503, "server misconfigured: AXON_REQUIRE_AUTH=1 but no key is set"), None
    return None, None


def _deny(path, rid, status, detail):
    REQS.inc(path=path, status=str(status))
    return JSONResponse({"detail": detail}, status_code=status,
                        headers={"X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})


@app.middleware("http")
async def guard(request: Request, call_next):
    raw = request.url.path
    path = raw if raw in ROUTES else "other"        # bounded metric labels
    rid = request.headers.get("x-request-id", "")
    rid = rid if _RID.match(rid) else uuid.uuid4().hex
    request.state.request_id, request.state.tenant = rid, None
    t0 = time.perf_counter()
    status = 500
    try:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            size = request.headers.get("content-length")
            if size is None or not size.isdigit():
                status = 411
                return _deny(path, rid, 411, "Content-Length required")
            if int(size) > MAX_BODY:
                status = 413
                return _deny(path, rid, 413, f"request body larger than {MAX_BODY} bytes")
        if raw not in OPEN:
            address = request.client.host if request.client else "unknown"
            denied, request.state.tenant = _authorize(raw, _bearer(request.headers.get("authorization", "")))
            if not denied and raw != "/metrics" and not _allowed(_identity(request.state.tenant, address)):
                denied = (429, "rate limit exceeded")
            if denied:
                status = denied[0]
                return _deny(path, rid, *denied)
        resp = await call_next(request)
        status = resp.status_code
        resp.headers["X-Request-ID"] = rid
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        if raw in UI:
            from .webui import CSP
            resp.headers["Content-Security-Policy"] = CSP
            resp.headers["X-Frame-Options"] = "DENY"
        REQS.inc(path=path, status=str(status))
        return resp
    finally:
        dt = time.perf_counter() - t0
        LAT.observe(dt, path=path)
        if raw not in ("/metrics", "/health", "/ready"):
            log.info(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "request_id": rid,
                                 "method": request.method, "route": path, "status": status, "ms": round(1000 * dt, 1),
                                 "tenant": request.state.tenant}))


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    documents: list[str] = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1)
    conditions: list[str] | None = Field(default=None, max_length=12)
    method: str = "grouped"
    explain: bool = True


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if _state.get("ready") or (os.environ.get("AXON_PRELOAD", "1") != "1" and "axon" in _state):
        return {"status": "ready", "index": bool(os.environ.get("AXON_INDEX")), "methods": list(METHODS)}
    return JSONResponse({"status": "loading" if "load_error" not in _state else "failed"}, status_code=503)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    # the exposition format's own content type; Prometheus 3 refuses targets that send none
    return PlainTextResponse(REGISTRY.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/rerank")
def rerank(req: RerankRequest):
    if req.method not in METHODS:
        raise HTTPException(422, f"method must be one of {list(METHODS)}")
    if len(req.documents) > MAX_DOCS:
        raise HTTPException(413, f"at most {MAX_DOCS} documents per request")
    if any(len(d) > MAX_CHARS for d in req.documents):
        raise HTTPException(413, f"documents are limited to {MAX_CHARS} characters")
    if req.conditions and any(len(c) > 500 for c in req.conditions):
        raise HTTPException(413, "conditions are limited to 500 characters")
    DOCS.observe(len(req.documents))
    results = model().rerank(req.query, req.documents, top_k=req.top_k, conditions=req.conditions,
                             explain=req.explain, method=req.method)
    return {"results": [asdict(r) for r in results]}


def _ui(name):
    def page():
        if os.environ.get("AXON_UI", "1") != "1":
            raise HTTPException(404, "Not Found")
        from . import webui
        return Response(getattr(webui, name), media_type=UI_TYPES[name])
    return page


for _path, _name in UI.items():
    app.add_api_route(_path, _ui(_name), methods=["GET"], include_in_schema=False)


@app.post("/ask")
def ask(req: AskRequest, request: Request):
    if not _ask_slots.acquire(blocking=False):
        INFLIGHT.inc()
        raise HTTPException(503, "server busy, retry shortly", headers={"Retry-After": "1"})
    with _inflight_lock:
        _inflight[0] += 1
    try:
        v, det = verifier(), detector()
        expand = os.environ.get("AXON_EXPAND") or None
        out = pipeline().answer(req.question, k=req.k, tenant=request.state.tenant,
                                retrieve_kw={"hops": HOPS, "hop_mode": "titles", "hop_slots": 2} if HOPS > 1 else None,
                                echo_filter=os.environ.get("AXON_ECHO_FILTER", "1") == "1",
                                expand=expand if expand in ("bm25", "append", "replace") else None,
                                follow_ups=FOLLOW_UPS,
                                **({"verifier": v} if v else {}), **({"detector": det} if det else {}))
        out["request_id"] = request.state.request_id
        return out
    except HTTPException:
        raise
    except PermissionError:
        raise HTTPException(403, "this index is multi-tenant: use a tenant key") from None
    except CircuitOpen:                          # generator down: fail fast, tell the client when to retry
        raise HTTPException(503, "generator unavailable, retry shortly", headers={"Retry-After": "10"}) from None
    except Exception as e:                       # generator unreachable, etc.: no internals in the reply
        oom = "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"
        log.info(json.dumps({"event": "ask_failed", "request_id": request.state.request_id,
                             "error": type(e).__name__, "detail": _redact(str(e))[:300]}))   # operators only; never in the reply
        if oom:                                  # the GPU is full right now: retryable, not a broken request
            with contextlib.suppress(Exception):
                import torch
                torch.cuda.empty_cache()
            raise HTTPException(503, "server out of GPU memory, retry shortly", headers={"Retry-After": "5"}) from None
        raise HTTPException(502, f"generation failed: {type(e).__name__}") from None
    finally:
        with _inflight_lock:
            _inflight[0] -= 1
        _ask_slots.release()
