ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home bear \
    && install -d -o bear -g bear /workspace

WORKDIR /app
COPY requirements.txt LICENSE ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY agents/*.py ./agents/
COPY repo_agent/*.py ./repo_agent/
COPY .bear/skills/code_review/SKILL.md ./.bear/skills/code_review/SKILL.md

WORKDIR /workspace
USER bear
ENTRYPOINT ["python", "-m", "repo_agent"]
