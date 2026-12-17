PY ?= $(shell command -v python3 2>/dev/null || echo python)

.PHONY: all download data train compare retrain test serve docker-up docker-down clean-data

all: download data train compare test

download:        ## public datasets (CSIC 2010, HttpParams, FWAF) -> data/01_raw
	$(PY) -m src.data.download

data:            ## raw -> interim -> processed -> train/val/test
	$(PY) -m src.data.synthetic
	$(PY) -m src.data.parser
	$(PY) -m src.data.cleaner
	$(PY) -m src.data.split

train:           ## train + tune threshold + evaluate + export both models
	$(PY) -m src.models.train --task all

compare:         ## before/after experiment -> artifacts/reports/comparison.json (dashboard tab)
	$(PY) -m src.models.experiment

retrain:         ## label captured lab traffic -> data -> train -> compare (after an attack run)
	bash deploy/retrain.sh

test:
	$(PY) -m pytest -q

serve:           ## inference API + dashboard on http://127.0.0.1:5000/dashboard
	$(PY) -m uvicorn src.serving.app:app --host 127.0.0.1 --port 5000

docker-up:       ## nginx(:8080) -> ML-WAF -> DVWA
	docker compose up --build -d

docker-down:
	docker compose down

clean-data:      ## remove generated data (keeps 01_raw)
	$(PY) -c "import shutil,pathlib; [p.unlink() for d in ('02_interim','03_processed') for p in pathlib.Path('data',d).glob('*.csv')]"
