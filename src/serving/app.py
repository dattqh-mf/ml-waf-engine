"""FastAPI inference service + monitoring dashboard.

  POST /v1/inspect       full request as JSON (proxies that can forward the body: Envoy ext_authz, Lua, mitmproxy)
  POST /v1/login-result  app reports login success/failure (improves brute-force accuracy)
  ANY  /auth             Nginx auth_request: reads X-Original-* headers, answers 200 allow / 403 block
  GET  /health
  GET  /dashboard        live + offline model dashboard
  GET  /api/stats        live counters, timeline, recent requests
  GET  /api/model        training metrics, curves, learned features
  POST /api/explain      score one string and show which n-grams drove the decision (not logged)
"""
import json
import logging
import os
import time
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import ROOT
from src.serving.monitor import Monitor
from src.serving.predictor import Predictor
from src.serving.schema import InspectRequest, LoginResult, Verdict

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("ml-waf")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    p = Predictor()
    capture = os.environ.get("WAF_CAPTURE_DIR", p.cfg.get("capture_dir"))
    state["predictor"] = p
    state["monitor"] = Monitor(ROOT / capture if capture else None)
    yield
    state.clear()


app = FastAPI(title="ML-WAF inference", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _inspect(req: InspectRequest) -> Verdict:
    p: Predictor = state["predictor"]
    t0 = time.perf_counter()
    try:
        v = p.inspect(req)
    except Exception:
        log.exception("inference failed")
        fail_open = p.cfg["fail_open"]
        v = Verdict(action="allow" if fail_open else "block", score=0.0, reason="inference error")
    v.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    state["monitor"].record(req, v)
    if v.action == "block":
        log.warning(json.dumps({"event": "block", "ip": req.ip, "method": req.method, "path": req.path,
                                **v.model_dump()}, ensure_ascii=False))
    return v


@app.get("/health")
def health():
    return {"status": "ok" if "predictor" in state else "loading"}


@app.post("/v1/inspect", response_model=Verdict)
def inspect(req: InspectRequest):
    return _inspect(req)


@app.post("/v1/login-result")
def login_result(r: LoginResult):
    state["predictor"].report_login(r.ip, r.username, r.success)
    return {"ok": True}


@app.api_route("/auth", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
def auth(request: Request):
    h = request.headers
    uri = urllib.parse.urlsplit(h.get("x-original-uri", "/"))
    # X-Real-IP is trusted only because this service is reachable solely from the proxy network
    req = InspectRequest(ip=h.get("x-real-ip") or request.client.host,
                         method=h.get("x-original-method", request.method), path=uri.path or "/",
                         query=uri.query, headers=dict(h), cookies=dict(request.cookies))
    v = _inspect(req)
    return Response(status_code=403 if v.action == "block" else 200,
                    headers={"X-WAF-Action": v.action, "X-WAF-Reason": v.reason})


# ---- dashboard ----
class ExplainRequest(BaseModel):
    text: str = Field(min_length=1, max_length=65536)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "dashboard.html")


@app.get("/api/stats")
def stats(minutes: int = 30):
    return state["monitor"].snapshot(max(1, min(minutes, 120)))


@app.get("/api/model")
def model_info():
    return state["predictor"].model_report()


@app.get("/api/compare")
def compare_info():
    """before/after comparison from `python -m src.models.experiment`; {} until it has been run."""
    f = ROOT / "artifacts" / "reports" / "comparison.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@app.get("/api/history")
def history_info():
    """One entry per train run (payload task) -> dashboard "learning progress" chart."""
    f = ROOT / "artifacts" / "reports" / "history.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("task") == "payload"]


@app.post("/api/explain")
def explain(r: ExplainRequest):
    return state["predictor"].explain(r.text)
