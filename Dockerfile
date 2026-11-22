FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[claude]"
COPY examples ./examples
ENTRYPOINT ["agentcheck"]
CMD ["run", "examples/suites/support.yaml", "--judge", "none"]
