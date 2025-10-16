FROM python:3.11-slim AS base

WORKDIR /app

# Environment setup
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy

# Install curl for healthcheck
RUN apt-get update && apt-get install -y curl \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Install Python dependencies
FROM base AS dependencies

# Install pip and uv
RUN pip install --upgrade pip && pip install uv

# Copy dependency files
COPY pyproject.toml uv.lock* ./

# Install dependencies using uv
RUN uv pip install --system --no-cache -r pyproject.toml

# Stage 3: Final application stage
FROM dependencies AS final

# Copy the entire application code
COPY . .

# Expose FastAPI port (should match CMD port)
EXPOSE 4000

# Healthcheck for ECS
HEALTHCHECK CMD curl -f http://localhost:4000/health || exit 1

# Run FastAPI app on port 4000 to match EXPOSE
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "4000"]
