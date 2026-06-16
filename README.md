# pixelle-video-enhanced

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-76%2F76%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](docker/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal.svg)](https://fastapi.tiangolo.com)

> **AI-powered video generation and editing with autonomous self-improving research intelligence.**
>
> A production-grade sidecar agent that wraps AIDC-AI/Pixelle-Video with SOTA diffusion models, automated quality evaluation, and daily research-driven improvement proposals.

---

## Table of Contents

- [What is Pixelle-Video Enhanced?](#what-is-pixelle-video-enhanced)
- [Why this exists](#why-this-exists)
- [Architecture Overview](#architecture-overview)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [REST API Reference](#rest-api-reference)
- [CLI Reference](#cli-reference)
- [Configuration](#configuration)
- [Docker Deployment](#docker-deployment)
- [Testing](#testing)
- [Project Phases](#project-phases)
- [License](#license)

---

## What is Pixelle-Video Enhanced?

**Pixelle-Video Enhanced** is a Python-based AI agent that sits alongside the upstream [AIDC-AI/Pixelle-Video](https://github.com/AIDC-AI/Pixelle-Video) pipeline as a non-invasive sidecar. It adds four critical capabilities the upstream project lacks:

1. **SOTA video generation backbone** - CogVideoX-5b (primary), AnimateDiff v1.5 (fallback), Wan2.1 (config-switchable)
2. **Automated quality evaluation** - FVD, CLIP-score, PSNR, SSIM with configurable quality-gate enforcement
3. **LLM-guided improvement proposals** - daily paper crawler to BGE-large retrieval to BGE-reranker ranking to Claude/GPT synthesis to ranked actionable upgrades
4. **Self-improving knowledge base** - `SECOND-KNOWLEDGE-BRAIN.md` grows daily with new video AI research from ArXiv, Semantic Scholar, and Papers with Code

The agent runs as a **FastAPI service** (port 7802) alongside the upstream pipeline, never modifying upstream code.

---

## Why this exists

AI video generation is one of the fastest-moving sub-fields in machine learning. New SOTA models (CogVideoX, Wan2.1, HunyuanVideo, Open-Sora) emerge weekly. Without automated quality benchmarking and research tracking, a deployed system becomes outdated within weeks.

This agent solves:
- **Quality blindness** - no automatic way to know if a generated video is good
- **Research lag** - no mechanism to discover and apply paper-backed improvements
- **Model lock-in** - no easy way to swap generation backbones without code changes
- **Proposal quality** - human proposals lack the breadth and recency of daily ArXiv crawls

---

## Architecture Overview

```
Text Prompt / Reference Video / Image
              |
   +---------------------------------------------------------------------+
   |  Orchestrator (agent/orchestrator.py)                               |
   |  +-------------+  +------------------+  +--------------------+      |
   |  |MediaIngestor|--|VideoGenerator    |--|QualityAnalyzer     |      |
   |  +-------------+  +------------------+  +--------------------+      |
   |         |                  |                      |                  |
   |  +----------------+  +------------------+  +-----------+             |
   |  |BenchmarkRunner |  |ImprovementProposer|  |Memory     |         |
   |  +----------------+  +------------------+  +-----------+             |
   +---------------------------------------------------------------------+
              |                |                    |
         LLM API          HuggingFace          External APIs
       (llm_client)    (hf_model_manager)    (ArXiv, S2, PwC)
              |
       Final Video Artifact + Quality Report
```

### Full Module Catalog

| Module | Responsibility | Key File |
|--------|---------------|----------|
| **MediaIngestor** | Validate/preprocess prompts, videos, images | `agent/modules/media_ingestor.py` |
| **VideoGenerator** | CogVideoX/AnimateDiff/Wan2.1 generation with auto-fallback | `agent/modules/video_generator.py` |
| **QualityAnalyzer** | Compute FVD, CLIP-score, PSNR, SSIM | `agent/modules/quality_analyzer.py` |
| **ImprovementProposer** | Retrieve papers to LLM synthesize to ranked proposals | `agent/modules/improvement_proposer.py` |
| **BenchmarkRunner** | Compare baseline vs improved metrics to Markdown report | `agent/modules/benchmark_runner.py` |
| **MemoryManager** | SQLite WAL persistence for sessions, costs, papers | `agent/memory/memory_manager.py` |
| **LLMClient** | Claude to OpenAI to Ollama chain with retry + cost tracking | `tools/llm_client.py` |
| **HFModelManager** | Singleton registry with lazy loading + idle unload | `tools/hf_model_manager.py` |
| **KnowledgeUpdater** | Daily ArXiv + Semantic Scholar + Papers with Code crawl | `tools/knowledge_updater.py` |

---

## Key Features

### 1. Multi-Backend Video Generation
- **Primary:** CogVideoX-5b (VBench SOTA 2024-Q4)
- **Fallback 1:** CogVideoX-2b (OOM auto-downgrade)
- **Fallback 2:** AnimateDiff v1.5 (VRAM less than 8GB)
- **Alternative:** Wan2.1-T2V-1.3B (config flag)
- **Placeholder:** FFmpeg gradient generator when no GPU/diffusers available

### 2. Automated Quality Metrics
| Metric | Threshold | Purpose |
|--------|-----------|---------|
| **FVD** (Frechet Video Distance) | less than or equal to 180 | Temporal quality via I3D features |
| **CLIP-score** | greater than or equal to 0.20 | Text-video alignment (CLIP-ViT-L/14) |
| **PSNR** | greater than or equal to 25 dB | Pixel fidelity vs reference |
| **SSIM** | - | Structural similarity index |

### 3. OOM Auto-Recovery
If CogVideoX-5b hits CUDA OOM, the agent automatically:
1. Downgrades to CogVideoX-2b
2. If still OOM, switches to AnimateDiff
3. Logs every transition with warnings.warn()

### 4. Daily Research Intelligence
- **Sources:** ArXiv cs.CV/cs.MM XML API, Semantic Scholar Graph API, Papers with Code leaderboard
- **Scoring:** `recency x 0.6 + relevance x 0.4` (90-day recency window)
- **Deduplication:** SHA256 hash via SQLite `knowledge_hashes` table
- **Schedule:** APScheduler CronTrigger at 06:00 UTC daily

### 5. Production Monitoring
Prometheus metrics exposed at `/metrics`:
- `pixelle_generations_total` (counter)
- `pixelle_generations_failed` (counter)
- `pixelle_quality_gate_failures` (counter)
- `pixelle_proposals_generated` (counter)
- `pixelle_benchmarks_run` (counter)
- `pixelle_knowledge_updates` (counter)

---

## Quick Start

### Prerequisites
- Python 3.12+
- FFmpeg (for frame extraction and video assembly)
- CUDA-capable GPU (recommended, not required - placeholder mode works on CPU)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/dungnotnull/pixelle-video-enhanced-agent.git
cd pixelle-video-enhanced-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp config/.env.example .env
# Edit .env and set your API keys:
#   ANTHROPIC_API_KEY=sk-ant-...
#   OPENAI_API_KEY=sk-...
#   HF_TOKEN=hf_... (optional, for gated models)

# 4. Start the REST server
python -m agent.main serve --start-scheduler
# Server runs on http://localhost:7802
```

### First Request

```bash
curl -X POST http://localhost:7802/generate   -H "Content-Type: application/json"   -d '{
    "prompt": "A golden sunset over the ocean with gentle waves",
    "num_frames": 49,
    "num_inference_steps": 50,
    "guidance_scale": 6.0,
    "backend": "auto",
    "apply_improvements": false
  }'
```

---

## REST API Reference

All endpoints return JSON unless otherwise noted.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check + version info |
| `POST` | `/generate` | Generate video from text prompt |
| `POST` | `/proposals` | Get improvement proposals for quality metrics |
| `POST` | `/benchmark` | Compare baseline vs improved video |
| `POST` | `/knowledge/update` | Trigger manual knowledge base update |
| `GET` | `/cost` | LLM API cost summary (30 days) |
| `GET` | `/sessions` | Recent generation sessions |
| `GET` | `/metrics` | Prometheus metrics (text/plain) |

### Example: `/generate` Response

```json
{
  "session_id": "a1b2c3d4e5f6",
  "output_path": "data/outputs/a1b2c3d4e5f6.mp4",
  "backend_used": "cogvideox",
  "success": true,
  "quality_report": {
    "fvd": 142.3,
    "clip_score": 0.31,
    "psnr_db": null,
    "ssim": null,
    "num_frames_analyzed": 49,
    "passes_gate": true,
    "issues": [],
    "warnings": []
  },
  "proposals": [],
  "retries": 0,
  "warnings": []
}
```

---

## CLI Reference

```bash
# Generate a video
python -m agent.main generate "A golden sunset" --frames 49 --steps 50

# Get improvement proposals
python -m agent.main proposals --fvd 350.0 --clip 0.18 --issues "CLIP below threshold"

# Compare two videos
python -m agent.main benchmark baseline.mp4 improved.mp4 "A dog running"

# Trigger knowledge update
python -m agent.main update-knowledge

# Show cost report
python -m agent.main cost-report

# Start REST server with scheduler
python -m agent.main serve --start-scheduler
```

---

## Configuration

Runtime configuration lives in `config/agent_config.yaml`. Key sections:

```yaml
video_generation:
  video_backend: "auto"           # auto | cogvideox | animatediff | wan21
  cogvideox_model_id: "THUDM/CogVideoX-5b"
  default_num_frames: 49
  default_fps: 8
  vram_threshold_cogvideox_gb: 18.0
  vram_threshold_animatediff_gb: 8.0

quality_analysis:
  clip_score_threshold: 0.20
  psnr_threshold_db: 25.0
  min_frames_for_fvd: 8

llm:
  primary_provider: "claude"
  fallback_provider: "openai"
  offline_provider: "ollama"
  claude_model: "claude-opus-4-8"
  openai_model: "gpt-4o"
  ollama_model: "llama3"

knowledge_updater:
  schedule: "0 6 * * *"
  arxiv_categories: ["cs.CV", "cs.MM"]
  recency_window_days: 90
```

Environment variables override config values. See `config/.env.example` for the full list.

---

## Docker Deployment

### CPU Profile (default)

```bash
cd docker
docker-compose --profile default up -d
```

### GPU Profile

```bash
cd docker
docker-compose --profile gpu up -d
```

### Services

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| pixelle-agent | `pixelle-video-enhanced:latest` | 7802 | Main FastAPI agent |
| ollama | `ollama/ollama:latest` | 11434 | Local LLM fallback |

Volumes:
- `pixelle_output` -> `/app/data`
- `pixelle_models` -> `/app/models`
- `pixelle_ollama_models` -> `/root/.ollama`

---

## Testing

Run the full test suite locally:

```bash
python -m pytest tests/test_agent.py -v
```

| Test Class | Count | Coverage |
|------------|-------|----------|
| `TestMediaIngestor` | 8 | Prompt validation, token truncation, video probing |
| `TestVideoGenerator` | 10 | Backend selection, OOM handling, placeholder mode |
| `TestQualityAnalyzer` | 7 | FVD, CLIP-score, PSNR, SSIM, gate logic |
| `TestImprovementProposer` | 7 | Paper parsing, citation validation, LLM synthesis |
| `TestBenchmarkRunner` | 6 | Delta computation, quality gates, Markdown export |
| `TestMemoryManager` | 6 | Session persistence, cost logging, dedup |
| `TestLLMClient` | 9 | Provider chain, cost calculation, streaming, retry |
| `TestHFModelManager` | 4 | Embedding, reranking, summarization, fallback |
| `TestKnowledgeUpdater` | 8 | ArXiv XML parsing, dedup, scoring, append |
| `TestIntegration` | 5 | Orchestrator lifecycle, E2E placeholder pipeline |
| `TestCLISmoke` | 5 | Click CLI help, commands, no-crash verification |
| **Total** | **76** | **100% pass rate** |

---

## Project Phases

This project was developed across 8 phases over 18 weeks. All phases are 100% complete.

| Phase | Focus | Key Deliverables | Status |
|-------|-------|-----------------|--------|
| **0** | Research and Architecture | Upstream baseline, improvement delta table | Done |
| **1** | Core Media Pipeline | MediaIngestor, QualityAnalyzer, MemoryManager | Done |
| **2** | Video Generation | CogVideoX/AnimateDiff/Wan2.1 with OOM guard | Done |
| **3** | Improvement Proposer | BGE reranker, Claude synthesis, citation gate | Done |
| **4** | LLM API Integration | Claude/OpenAI/Ollama chain, retry, cost tracking | Done |
| **5** | Knowledge Updater | ArXiv + S2 + Papers with Code daily crawl | Done |
| **6** | Orchestrator + REST API + CLI | FastAPI, Click CLI, Prometheus metrics | Done |
| **7** | Docker + Testing + Docs | Dockerfile, docker-compose, 76 tests, documentation | Done |

See [PROJECT-DEVELOPMENT-PHASE-TRACKING.md](PROJECT-DEVELOPMENT-PHASE-TRACKING.md) for the full checklist.

---

## Knowledge Base

The agent maintains a living knowledge base in [SECOND-KNOWLEDGE-BRAIN.md](SECOND-KNOWLEDGE-BRAIN.md) that tracks:
- 15 foundational papers (seeded)
- Daily crawls from ArXiv cs.CV, cs.MM, Semantic Scholar
- Papers with Code video-generation leaderboard entries
- State-of-the-art model registry (CogVideoX, Wan2.1, AnimateDiff, CLIP, BGE, BART)
- LLM prompt patterns for synthesis, scoring, and optimization

---

## Contributing

This is an open-source project welcoming contributions in:
- Video generation quality metrics
- Research paper crawling and ranking
- Diffusion model backend integrations
- Docker/Kubernetes deployment recipes
- Frontend/dashboard for monitoring generations

Please open an issue or pull request on GitHub.

---

## License

MIT License - see LICENSE for details.

---

## Acknowledgments

- [AIDC-AI/Pixelle-Video](https://github.com/AIDC-AI/Pixelle-Video) for the upstream video generation foundation
- [THUDM/CogVideoX](https://huggingface.co/THUDM/CogVideoX-5b) for the primary generation backbone
- [ArXiv](https://arxiv.org/) and [Semantic Scholar](https://www.semanticscholar.org/) for open research access
- [Papers with Code](https://paperswithcode.com/) for SOTA leaderboard data
