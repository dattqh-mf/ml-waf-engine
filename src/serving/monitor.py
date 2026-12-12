"""Live statistics for the dashboard + JSONL capture of every inspected request.

The capture files (data/01_raw/captured/*.jsonl) are the raw material for collecting real
traffic later (e.g. Kali vs DVWA/Juice Shop): label them, then add them as a source.
Secrets in query/body are masked before anything is stored or shown.
"""
import json
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

SECRET_RE = re.compile(r"((?:^|[?&;\s])(?:password|passwd|pass|pwd|token|csrf_token|user_token|secret)=)[^&;\s]*", re.I)


def redact(s: str) -> str:
    return SECRET_RE.sub(r"\1***", s)


class Monitor:
    def __init__(self, capture_dir: Path | None = None, recent: int = 300, keep_minutes: int = 120):
        self.recent = deque(maxlen=recent)
        self.minutes: dict[int, Counter] = {}
        self.totals, self.by_type = Counter(), Counter()
        self.latencies = deque(maxlen=5000)
        self.keep_minutes = keep_minutes
        self.capture_dir = capture_dir
        self.started = time.time()
        self.lock = threading.Lock()

    def record(self, req, verdict, now: float | None = None):
        now = now or time.time()
        ev = {
            "ts": round(now, 3), "ip": req.ip, "method": req.method, "path": req.path,
            "query": redact(req.query)[:2000], "body": redact(req.body)[:2000],
            "action": verdict.action, "attack_type": verdict.attack_type,
            "score": round(verdict.score, 4), "reason": verdict.reason, "latency_ms": verdict.latency_ms,
        }
        minute = int(now // 60) * 60
        with self.lock:
            self.recent.append(ev)
            self.totals[verdict.action] += 1
            if verdict.attack_type:
                self.by_type[verdict.attack_type] += 1
            self.latencies.append(verdict.latency_ms)
            self.minutes.setdefault(minute, Counter())[verdict.attack_type or "allowed"] += 1
            for m in [m for m in self.minutes if m < minute - self.keep_minutes * 60]:
                del self.minutes[m]
            if self.capture_dir:
                # shortcut: open/append per event is fine for lab traffic; batch or use a queue above ~1k req/s
                self.capture_dir.mkdir(parents=True, exist_ok=True)
                with open(self.capture_dir / f"waf-{datetime.fromtimestamp(now):%Y%m%d}.jsonl", "a",
                          encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def snapshot(self, minutes: int = 30, now: float | None = None) -> dict:
        now = now or time.time()
        last = int(now // 60) * 60
        with self.lock:
            lat = sorted(self.latencies)
            timeline = [{"t": m, **self.minutes.get(m, {})} for m in range(last - (minutes - 1) * 60, last + 60, 60)]
            return {
                "now": now, "uptime_s": round(now - self.started),
                "totals": {"requests": sum(self.totals.values()), "blocked": self.totals["block"],
                           "allowed": self.totals["allow"]},
                "by_type": dict(self.by_type),
                "latency_ms": {"p50": lat[len(lat) // 2] if lat else None,
                               "p95": lat[int(len(lat) * 0.95)] if lat else None,
                               "max": lat[-1] if lat else None},
                "timeline": timeline,
                "recent": list(self.recent)[-100:][::-1],
            }
