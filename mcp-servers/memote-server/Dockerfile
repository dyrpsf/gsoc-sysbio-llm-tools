FROM python:3.11-slim

WORKDIR /app

COPY mcp-servers/memote-server/requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --default-timeout=120 -r requirements.txt

COPY sysbio_drylab/__init__.py sysbio_drylab/memote_parser.py ./sysbio_drylab/
COPY mcp-servers/memote-server/memote_filter.py mcp-servers/memote-server/server.py ./

EXPOSE 5002

CMD ["python", "server.py"]