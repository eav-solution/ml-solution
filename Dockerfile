# Môi trường chạy cố định: Python 3.12 + libgomp (OpenMP cho LightGBM) + uv
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
# venv nằm ngoài /app để không đụng thư mục project được mount vào
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen
ENV PATH="/opt/venv/bin:$PATH"
