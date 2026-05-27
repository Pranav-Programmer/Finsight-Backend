# ── FinSight Backend — Lightweight Docker Image ──────────────────
# No torch, no CUDA — keeps the image small for Render free tier

FROM python:3.11-slim

# Prevent Python from writing .pyc and enable unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Create a non-root user for security
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Drop root privileges
RUN chown -R appuser:appgroup /app
USER appuser

# Render injects PORT at runtime; default to 8000
ENV PORT=8000

EXPOSE ${PORT}

# Use shell form so ${PORT} is expanded at runtime
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
