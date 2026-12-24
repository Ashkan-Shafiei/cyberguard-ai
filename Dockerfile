FROM python:3.12.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
COPY cyberguard/ cyberguard/
COPY data/ data/
COPY reference/ reference/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY docs/protocol.md docs/protocol.md
COPY checksums.json run.py pyproject.toml requirements-core.lock ./
RUN mkdir -p runs && chown 10001:10001 runs
USER 10001:10001
ENTRYPOINT ["python","-B","run.py"]
CMD ["run"]
