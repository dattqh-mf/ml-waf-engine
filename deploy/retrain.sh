#!/usr/bin/env bash
# One command on the Ubuntu VM: fold freshly-captured lab traffic into training data,
# retrain, and refresh the before/after comparison. Run it after each attack campaign.
#
#   ATTACKER=192.168.148.129 BENIGN=192.168.148.1 ./deploy/retrain.sh
#
# ATTACKER = Kali IP (its requests -> attack labels on mapped pages)
# BENIGN   = IP that only browsed normally (its requests -> normal)
# Extra attacker page->label pairs: MAP="/rest/user/login=sqli /x=xss"
set -euo pipefail
cd "$(dirname "$0")/.."

ATTACKER="${ATTACKER:-192.168.148.129}"
BENIGN="${BENIGN:-192.168.148.1}"
# Ubuntu thường chỉ có python3 (không có lệnh `python`)
PY="${PY:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3

echo "==> label captured traffic (attacker=$ATTACKER benign=$BENIGN)"
$PY -m src.data.label_captured --attacker $ATTACKER --benign $BENIGN ${MAP:+--map $MAP}

echo "==> rebuild dataset + train + compare"
make data train compare PY="$PY"

echo "==> done. Open the dashboard (make serve) -> tab 'So sánh trước/sau' to see the gain."
