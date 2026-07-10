FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY clinigate ./clinigate
RUN pip install --no-cache-dir .

COPY samples ./samples
COPY deploy/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
