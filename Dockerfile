FROM python:3.11-slim

WORKDIR /app

# installing openmp runtime needed by lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "pandas>=2.2" "pyarrow>=15" "numpy>=1.26" "scipy>=1.12" "scikit-learn==1.8.0" \
    "lightgbm>=4.3" "joblib>=1.3" "pyyaml>=6" "python-dotenv>=1.0" "pydantic>=2.6" \
    "qdrant-client>=1.10" "google-genai>=1.0" "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx>=0.27"

COPY config/ config/
COPY data/ data/
COPY src/ src/
COPY artifacts/ artifacts/

EXPOSE 8000

CMD ["sh", "-c", "python -c 'from src.diagnosis import build_index; build_index()' && uvicorn src.api:app --host 0.0.0.0 --port 8000"]
