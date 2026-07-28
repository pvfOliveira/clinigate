FROM python:3.12-slim

WORKDIR /app

# portcullis is a git+https dependency — pip needs git to fetch it
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY clinigate ./clinigate
RUN pip install --no-cache-dir .

COPY samples ./samples
COPY deploy/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
