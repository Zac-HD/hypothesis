FROM mirror.gcr.io/library/python:3.12-slim
COPY ca.crt /usr/local/share/ca-certificates/session-proxy.crt
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git build-essential ca-certificates >/dev/null \
    && update-ca-certificates >/dev/null && rm -rf /var/lib/apt/lists/*
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt UV_NATIVE_TLS=true GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt \
    UV_LINK_MODE=hardlink UV_CACHE_DIR=/bench/.uv-cache PYTHONDONTWRITEBYTECODE=1 GIT_LFS_SKIP_SMUDGE=1
COPY uv /usr/local/bin/uv
COPY hypothesis-*.whl /wheels/
WORKDIR /bench
