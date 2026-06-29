FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r requirements.txt

COPY analysis.py .
COPY analyze.py .

ENV HF_HOME=/models
ENV HF_HUB_OFFLINE=1

ENTRYPOINT ["python", "analyze.py"]
