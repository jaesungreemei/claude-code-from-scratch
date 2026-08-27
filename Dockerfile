FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    redis-tools \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi \
    "uvicorn[standard]"

EXPOSE 8001

CMD ["uvicorn", "agent_server:app", "--host", "0.0.0.0", "--port", "8001", "--reload"]
