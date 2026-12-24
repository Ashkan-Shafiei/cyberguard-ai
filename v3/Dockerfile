FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 LANGSMITH_TRACING=false HOME=/tmp
COPY v3/requirements.lock /app/
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.lock
COPY configs/study.json configs/study.json
COPY cyberguard/ cyberguard/
COPY scripts/ scripts/
COPY v3/ v3/
USER 10001:10001
CMD ["python", "-B", "-m", "unittest", "v3.test_v3.Safety", "v3.test_contracts"]
