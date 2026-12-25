FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY mcp-servers/cobrapy-server/requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --default-timeout=120 -r requirements.txt

COPY sysbio_drylab ./sysbio_drylab
COPY mcp-servers/cobrapy-server/server.py ./

EXPOSE 5001

CMD ["python", "server.py"]