FROM python:3.12-slim

# System dependencies: ffmpeg for video processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN groupadd -r agentuser && useradd -r -g agentuser agentuser

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY agent/ ./agent/
COPY tools/ ./tools/
COPY config/ ./config/
COPY SECOND-KNOWLEDGE-BRAIN.md ./

# Create data directories
RUN mkdir -p data/outputs data/benchmarks models && \
    chown -R agentuser:agentuser /app

USER agentuser

EXPOSE 7802

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7802/health || exit 1

ENTRYPOINT ["python", "-m", "agent.main"]
CMD ["serve", "--host", "0.0.0.0", "--port", "7802", "--start-scheduler"]
