FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data_spec ./data_spec
RUN pip install --no-cache-dir -e ".[run]" && useradd --create-home app && mkdir /models && chown app /models
ENV CALLTEXT_STORE=/models
USER app
VOLUME /models
EXPOSE 8000
# The models are downloaded on the first run and checked against their SHA-256; mount /models to keep them.
CMD ["sh", "-c", "calltext fetch && calltext serve --host 0.0.0.0"]
