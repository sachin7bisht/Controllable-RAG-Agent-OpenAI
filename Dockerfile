# ---------- Base Image ----------
FROM python:3.10-slim

# ---------- Environment Setup ----------
WORKDIR /app

# Prevent Python from writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ---------- System Dependencies ----------
# Avoid interactive prompts and reduce package recommendations to keep image small.
ENV DEBIAN_FRONTEND=noninteractive
RUN set -eux; \
    apt-get update; \
    # retry install a few times to reduce failures from transient network/DNS issues
    for i in 1 2 3; do \
        apt-get install -y --no-install-recommends --fix-missing \
            ca-certificates \
            apt-transport-https \
            gnupg \
            build-essential \
            libffi-dev \
            curl && break || sleep 5; \
    done; \
    rm -rf /var/lib/apt/lists/*

# ---------- Copy Project ----------
COPY . /app

# ---------- Install Python Dependencies ----------
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# ---------- Set Environment Variables ----------
# (These will be overridden by runtime args)
ENV OPENAI_API_KEY=""
ENV MODEL_NAME="gpt-4o-mini"
ENV VECTORSTORE_PATH="./data/vectorstore"

# ---------- Default Command ----------
# By default, run the simulation script
CMD ["python", "simulate_agent.py"]