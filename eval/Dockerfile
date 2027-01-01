FROM docker.io/library/python:3.12-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir "lm_eval[api]==0.4.13"

WORKDIR /work
CMD ["python3", "/work/harness.py", "--help"]
