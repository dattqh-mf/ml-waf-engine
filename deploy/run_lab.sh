#!/usr/bin/env bash
# Lab on the Ubuntu VM: ML service (:5000, dashboard) + inline proxies for DVWA (:5001) and Juice Shop (:5002).
# All bind to 127.0.0.1; nginx (deploy/nginx-lab.conf) is the only public entry. Ctrl+C stops everything.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
mkdir -p logs
[ -f artifacts/models/payload_model.joblib ] || { echo "No model: run 'make download data train' first"; exit 1; }

trap 'kill 0' EXIT
$PY -m uvicorn src.serving.app:app --host 127.0.0.1 --port 5000 >logs/waf.log 2>&1 &
for _ in $(seq 60); do curl -sf 127.0.0.1:5000/health | grep -q ok && break; sleep 1; done
curl -sf 127.0.0.1:5000/health | grep -q ok || { echo "ML service failed to start:"; tail -20 logs/waf.log; exit 1; }

WAF_UPSTREAM=${DVWA_UPSTREAM:-http://127.0.0.1:8080} $PY -m uvicorn src.serving.proxy:app --host 127.0.0.1 --port 5001 >logs/proxy-dvwa.log 2>&1 &
WAF_UPSTREAM=${JUICE_UPSTREAM:-http://127.0.0.1:3000} $PY -m uvicorn src.serving.proxy:app --host 127.0.0.1 --port 5002 >logs/proxy-juice.log 2>&1 &
echo "ML-WAF up. Dashboard: http://127.0.0.1:5000/dashboard   logs: ./logs   captured: data/01_raw/captured/"
wait
