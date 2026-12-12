"""Inference: brute force (ML on behaviour) -> CSRF (rules) -> SQLi/XSS (ML on payload)."""
import threading
import time
import urllib.parse
from collections import defaultdict, deque

import pandas as pd

from src.config import ROOT, load_config
from src.data.cleaner import norm
from src.data.parser import request_to_text
from src.features.behavior_features import bf_features
from src.models.evaluate import attack_scores
from src.models.explain import explain, feature_names, top_features
from src.models.export import load_bundle
from src.serving.schema import InspectRequest, Verdict

STATE_CHANGING = {"POST", "PUT", "PATCH", "DELETE"}


class BruteForceTracker:
    """Sliding window of events per IP: [ts, is_login, failed, user, pending].

    A login POST seen by the proxy counts as a failed attempt until the app reports success,
    so it still works when only the proxy (no app callback) is in place.
    shortcut: in-memory, per process; move to Redis when running several WAF workers.
    """

    def __init__(self, bundle: dict):
        self.model, self.threshold = bundle["model"], bundle["threshold"]
        self.window, self.features = bundle["window_sec"], bundle["features"]
        self.idx = list(self.model.classes_).index("bruteforce")
        self.events = defaultdict(deque)
        self.lock = threading.Lock()

    def _window(self, ip, now):
        q = self.events[ip]
        while q and q[0][0] < now - self.window:
            q.popleft()
        return q

    def add(self, ip, now, is_login, user=""):
        with self.lock:
            self._window(ip, now).append([now, is_login, is_login, user, is_login])

    def report_login(self, ip, user, success, now):
        with self.lock:
            q = self._window(ip, now)
            for e in reversed(q):
                if e[1] and e[4]:
                    e[2], e[3], e[4] = not success, user or e[3], False
                    return
            q.append([now, True, not success, user, False])

    def score(self, ip, now) -> float:
        with self.lock:
            q = self._window(ip, now)
            if not any(e[1] for e in q):
                return 0.0
            x = pd.DataFrame([bf_features(q, self.window)], columns=self.features)
        return float(self.model.predict_proba(x)[0][self.idx])


class Predictor:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_config("model_config")["serving"]
        self.cfg = cfg
        self.payload = load_bundle(ROOT / cfg["payload_model"])
        self.bf_bundle = load_bundle(ROOT / cfg["bruteforce_model"])
        self.bf = BruteForceTracker(self.bf_bundle)
        self.allowed_hosts = set(cfg["allowed_hosts"])
        self.login_paths = set(cfg["login_paths"])
        self.names = feature_names(self.payload["model"])
        union = self.payload["model"].named_steps["features"].named_steps["union"]
        # shorter than the smallest n-gram = no learned evidence (e.g. "GET /"); the model would only guess
        self.min_len = dict(union.transformer_list)["tfidf"].ngram_range[0]
        self._report = None

    def _no_payload(self, text: str) -> bool:
        return len(norm(text)) < self.min_len

    def model_report(self) -> dict:
        if self._report is None:
            p, b = self.payload, self.bf_bundle
            self._report = {
                "payload": {k: p.get(k) for k in ("algorithm", "threshold", "classes", "trained_at",
                                                  "sklearn_version", "metrics")},
                "learned": top_features(p["model"], p["classes"], self.names),
                "bruteforce": {k: b.get(k) for k in ("threshold", "trained_at", "metrics", "feature_importance",
                                                     "window_sec")},
            }
        return self._report

    def explain(self, text: str) -> dict:
        p = self.payload
        out = explain(p["model"], p["classes"], self.names, text[:p["max_text_len"]])
        if self._no_payload(text):
            out.update(attack_score=0.0, contributions=[], note="too short to carry a payload; allowed without scoring")
        out["threshold"] = p["threshold"]
        out["action"] = "block" if out["attack_score"] >= p["threshold"] else "allow"
        return out

    def payload_score(self, req: InspectRequest) -> tuple[str, float]:
        text = request_to_text(req.path, req.query, req.body, self.payload["max_text_len"])
        if self._no_payload(text):
            return "normal", 0.0
        proba = self.payload["model"].predict_proba([text])
        score, kind = attack_scores(proba, self.payload["classes"])
        return str(kind[0]), float(score[0])

    def check_csrf(self, req: InspectRequest) -> str | None:
        if req.method.upper() not in STATE_CHANGING:
            return None
        h = {k.lower(): v for k, v in req.headers.items()}
        c = self.cfg["csrf"]
        source = h.get("origin") or h.get("referer")
        if not source:  # non-browser clients (curl, sqlmap, hydra) send neither
            return "missing Origin/Referer" if c.get("require_origin") else None
        if urllib.parse.urlsplit(source).netloc not in self.allowed_hosts:
            return "foreign Origin/Referer"
        token = req.cookies.get(c["cookie"])
        if token:
            sent = h.get(c["header"]) or urllib.parse.parse_qs(req.body).get(c["form_field"], [None])[0]
            if sent != token:
                return "CSRF token mismatch"
        return None

    def inspect(self, req: InspectRequest, now: float | None = None) -> Verdict:
        now = now or time.time()
        is_login = req.method.upper() == "POST" and req.path in self.login_paths
        user = urllib.parse.parse_qs(req.body).get(self.cfg["login_username_field"], [""])[0] if is_login else ""
        self.bf.add(req.ip, now, is_login, user)

        bf = self.bf.score(req.ip, now)
        if bf >= self.bf.threshold:
            return Verdict(action="block", attack_type="bruteforce", score=bf, reason="login brute force")
        csrf = self.check_csrf(req)
        if csrf:
            return Verdict(action="block", attack_type="csrf", score=1.0, reason=csrf)
        kind, score = self.payload_score(req)
        if score >= self.payload["threshold"]:
            return Verdict(action="block", attack_type=kind, score=score, reason=f"{kind} payload")
        return Verdict(action="allow", score=score, reason="ok")

    def report_login(self, ip, username, success, now=None):
        self.bf.report_login(ip, username, success, now or time.time())
