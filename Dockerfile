FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
# models are trained outside the image (make data train) and baked in here
COPY artifacts/models/ artifacts/models/

RUN useradd --create-home waf && mkdir -p data/01_raw/captured && chown -R waf data
USER waf
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "5000"]
