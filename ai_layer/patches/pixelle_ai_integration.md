# Pixelle-Video Enhanced — AI Layer Integration Guide

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│  Client (curl / UI / other agent)                        │
└──────────────────────────────────────────────────────────┘
           │  HTTP :7802
           ▼
┌──────────────────────────────────────────────────────────┐
│  Pixelle-Video Enhanced Agent (FastAPI :7802)            │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐  │
│  │MediaIngestor│→ │VideoGenerator│→ │QualityAnalyzer │  │
│  └─────────────┘  └──────────────┘  └────────────────┘  │
│         ↕                                    ↕           │
│  ┌──────────────────┐  ┌────────────────────────────┐   │
│  │ImprovementProposer│ │   BenchmarkRunner          │   │
│  └──────────────────┘  └────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────┐    │
│  │  MemoryManager (SQLite WAL)                      │    │
│  └──────────────────────────────────────────────────┘    │
│  ┌────────────┐  ┌────────────┐  ┌──────────────────┐   │
│  │LLMClient   │  │HFModelMgr  │  │KnowledgeUpdater  │   │
│  │(Claude/GPT)│  │(CogVideoX/ │  │(ArXiv daily)     │   │
│  │            │  │CLIP/BGE)   │  │                  │   │
│  └────────────┘  └────────────┘  └──────────────────┘   │
└──────────────────────────────────────────────────────────┘
           │  subprocess / HTTP
           ▼
┌──────────────────────────────────────────────────────────┐
│  Upstream Pixelle-Video (AIDC-AI/Pixelle-Video)          │
│  (unmodified upstream code)                              │
└──────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# 1. Clone and setup
git clone <this-repo> pixelle-video-enhanced
cd pixelle-video-enhanced/2

# 2. Configure environment
cp config/.env.example .env
# Edit .env: set ANTHROPIC_API_KEY, OPENAI_API_KEY

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the agent
python -m agent.main serve --start-scheduler

# 5. Or use Docker
cd docker && docker-compose --profile default up -d
# GPU: docker-compose --profile gpu up -d
```

## REST API Reference

### Generate Video
```bash
curl -X POST http://localhost:7802/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A golden sunset over the ocean with gentle waves",
    "num_frames": 49,
    "num_inference_steps": 50,
    "guidance_scale": 6.0,
    "backend": "auto",
    "apply_improvements": false
  }'
```

### Get Improvement Proposals
```bash
curl -X POST http://localhost:7802/proposals \
  -H "Content-Type: application/json" \
  -d '{
    "fvd": 350.0,
    "clip_score": 0.18,
    "issues": ["CLIP-score below threshold 0.20"]
  }'
```

### Benchmark Comparison
```bash
curl -X POST http://localhost:7802/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "baseline_video_path": "/data/baseline.mp4",
    "improved_video_path": "/data/improved.mp4",
    "prompt": "A cat playing with a ball of yarn",
    "proposals_applied": ["Increased inference steps to 100"]
  }'
```

### Trigger Knowledge Update
```bash
curl -X POST http://localhost:7802/knowledge/update
```

### Cost Report
```bash
curl http://localhost:7802/cost
```

### Prometheus Metrics
```bash
curl http://localhost:7802/metrics
```

### Health Check
```bash
curl http://localhost:7802/health
```

## CLI Quick Reference

```bash
# Generate a video
python -m agent.main generate "A golden sunset" --frames 49 --steps 50

# Get improvement proposals
python -m agent.main proposals --fvd 350.0 --clip 0.18 --issues "CLIP below threshold"

# Compare two videos
python -m agent.main benchmark baseline.mp4 improved.mp4 "A dog running"

# Trigger knowledge update
python -m agent.main update-knowledge

# Show 30-day cost report
python -m agent.main cost-report

# Start REST server with scheduler
python -m agent.main serve --start-scheduler
```

## Cross-Agent Integration

### headroom-enhanced (Folder 1)
Both agents are in Cluster A (Creative Media). Integration use cases:
- Pass Pixelle-Video generated frames through headroom-enhanced for VMAF quality check
- Share SECOND-KNOWLEDGE-BRAIN.md research papers on video quality metrics
- headroom-enhanced provides baseline quality scores for benchmark comparison

```python
# Example: headroom reports low quality → pixelle re-generates
import requests
headroom_metrics = requests.post("http://headroom-agent:7801/analyze", json={"video_path": video}).json()
if headroom_metrics["vmaf"] < 60:
    pixelle_result = requests.post("http://pixelle-agent:7802/generate", json={
        "prompt": original_prompt, "apply_improvements": True
    })
```

### ai-benchmark-agent (Folder 22)
Set `ANTHROPIC_BASE_URL=http://ai-benchmark-agent:8022/anthropic` to route all LLM calls through
the benchmark proxy, enabling cost tracking, quality scoring, and comparison reports across agents.

### academic-research-enhanced (Folder 18)
Both agents need ArXiv paper crawling. Schedule `academic-research-enhanced` to push new video AI
papers to Pixelle-Video's `SECOND-KNOWLEDGE-BRAIN.md` via a shared volume mount.

## Prometheus Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `pixelle_generations_total` | counter | Total video generation requests |
| `pixelle_generations_failed` | counter | Failed generation attempts |
| `pixelle_quality_gate_failures` | counter | Quality gate CLIP-score failures |
| `pixelle_proposals_generated` | counter | Improvement proposals generated |
| `pixelle_benchmarks_run` | counter | Benchmark comparisons run |
| `pixelle_knowledge_updates` | counter | Knowledge base update runs |
| `pixelle_memory_generation_sessions` | gauge | Total sessions in DB |
| `pixelle_memory_known_papers` | gauge | Papers in knowledge hash DB |

## Production Hardening Checklist

- [ ] Set `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in production secrets (not .env file)
- [ ] Mount `/app/data` and `/app/models` as persistent volumes
- [ ] Configure GPU resource reservation in docker-compose.yml
- [ ] Set up Prometheus scrape job for `:7802/metrics`
- [ ] Test `--profile gpu` before production deployment
- [ ] Verify Ollama is running for privacy mode / offline fallback
- [ ] Run `python -m pytest tests/test_agent.py -v` before deploy
- [ ] Set log level to `warning` in production (`LOG_LEVEL=warning`)
- [ ] Enable `PRIVACY_MODE=true` if processing sensitive content
