# CLAUDE.md — Pixelle-Video Enhanced Agent

## Agent Identity
**Name:** pixelle-video-enhanced
**Tagline:** AI-powered video generation & editing with autonomous self-improving research intelligence
**Build Phase:** Phase 0 — Architecture & Upstream Baseline
**Cluster:** A — Autonomous Creative Media Agents

---

## Problem Statement
Video generation and editing at professional quality requires access to state-of-the-art diffusion models, quality evaluation pipelines, and continuous knowledge of the latest research advances. The upstream AIDC-AI/Pixelle-Video provides a capable OSS video generation foundation, but it lacks:
1. Automatic integration with SOTA video diffusion models (CogVideoX, AnimateDiff, Wan2.1)
2. Quantitative quality evaluation (FVD, CLIP-score, PSNR, SSIM)
3. LLM-guided research paper synthesis for continuous self-improvement
4. A daily/weekly research crawler that feeds new findings into a living knowledge base
This agent forks Pixelle-Video, adds all four capabilities as a non-invasive AI sidecar layer, and exposes a REST API + CLI interface.

---

## Agent Architecture (numbered steps)

```
User Request (text prompt / reference video / image)
        ↓
1. MediaIngestor — validate & preprocess input media
        ↓
2. VideoGenerator — generate video via CogVideoX / AnimateDiff / Wan2.1
        ↓
3. QualityAnalyzer — compute FVD, CLIP-score, PSNR, SSIM
        ↓
4. QualityGate ── PASS ──→ 5. Output artifact delivery
           └── FAIL ──→ ImprovementProposer → retry with patched params
        ↓
6. BenchmarkRunner — compare before/after metrics; log to MemoryManager
        ↓
7. ImprovementProposer — retrieve latest papers → LLM synthesis → ranked proposals
        ↓
8. MemoryManager — persist session, metrics, proposals, LLM costs
        ↓
9. KnowledgeUpdater (daily cron) — ArXiv cs.CV/cs.MM → SECOND-KNOWLEDGE-BRAIN.md
```

---

## Module List (`agent/modules/`)

| File | Responsibility |
|------|---------------|
| `media_ingestor.py` | Validate, probe, and preprocess input media (video files, image frames, text prompts) |
| `video_generator.py` | Orchestrate video generation via CogVideoX (primary), AnimateDiff (fallback), Wan2.1 (alt) |
| `quality_analyzer.py` | Compute FVD, CLIP-score, PSNR, SSIM per-frame and per-clip quality metrics |
| `improvement_proposer.py` | Retrieve & rerank research papers → LLM synthesis → ranked improvement proposals |
| `benchmark_runner.py` | Compare baseline vs. improved metrics, evaluate quality gates, produce Markdown report |

---

## HuggingFace Models

| Model ID | Task | Why Chosen |
|----------|------|-----------|
| `THUDM/CogVideoX-5b` | Primary video generation (text-to-video, image-to-video) | SOTA on VBench leaderboard as of 2024-Q4; 5B params, Apache-2.0 |
| `guoyww/animatediff-motion-adapter-v1-5-2` | AnimateDiff motion adapter fallback | Lightweight adapter for SD-1.5 base; fast inference |
| `openai/clip-vit-large-patch14` | CLIP-score quality metric | Standard CLIP model; same variant used in CLIP-score papers |
| `BAAI/bge-large-en-v1.5` | Paper & proposal embedding (1024-dim) | #1 on MTEB v1 English; best for dense retrieval |
| `BAAI/bge-reranker-large` | Cross-encoder reranking of retrieved papers | Highest reranking NDCG on BEIR benchmark |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast semantic similarity & topic clustering | 384-dim, 80ms/batch CPU; good balance speed/quality |
| `facebook/bart-large-cnn` | Paper abstract summarization | Best ROUGE-2 on CNN/DailyMail; used for knowledge synthesis |

---

## LLM API Integration

| Provider | Priority | Use Cases |
|----------|----------|----------|
| Claude (claude-opus-4-8) | Primary | Improvement proposal synthesis, multi-paper reasoning, benchmark narrative |
| OpenAI (gpt-4o) | Fallback | Same tasks when Claude is unavailable; multimodal video frame analysis |
| Ollama (llama3/mistral) | Offline | Privacy mode, high-volume prompt preprocessing, cost-critical batch tasks |

---

## Knowledge Crawl Sources

| Source | Category | Update Frequency |
|--------|----------|-----------------|
| ArXiv cs.CV | Computer Vision | Daily |
| ArXiv cs.MM | Multimedia | Daily |
| Semantic Scholar graph API | Video AI papers | Daily |
| Papers with Code (video-generation leaderboard) | SOTA model rankings | Daily |
| CVPR/ICLR/NeurIPS proceedings | Top venue papers | Weekly |
| HuggingFace Papers daily digest | New model releases | Daily |

---

## Supporting Tools (`tools/`)

| File | Responsibility |
|------|---------------|
| `knowledge_updater.py` | Crawl ArXiv + Semantic Scholar + PwC daily; append to `SECOND-KNOWLEDGE-BRAIN.md`; SHA256 dedup |
| `llm_client.py` | Unified Claude/GPT-4o/Ollama client with automatic fallback, retry, cost tracking |
| `hf_model_manager.py` | Singleton model registry; lazy loading; CUDA auto-detect; 600s idle unload |

---

## Active Development Tasks

- [ ] Phase 0: Fork AIDC-AI/Pixelle-Video; document upstream baseline metrics (FVD/CLIP)
- [ ] Phase 1: Implement MediaIngestor + QualityAnalyzer (FVD, CLIP-score, PSNR, SSIM)
- [ ] Phase 2: Implement VideoGenerator with CogVideoX primary + AnimateDiff fallback
- [ ] Phase 3: Implement ImprovementProposer + BenchmarkRunner
- [ ] Phase 4: Integrate LLM API (Claude/GPT) into proposal synthesis pipeline
- [ ] Phase 5: Implement KnowledgeUpdater daily crawl pipeline
- [ ] Phase 6: Docker containerization + test suite
- [ ] Phase 7: Cross-agent integration (headroom-enhanced, ai-benchmark-agent)

---

## Improvement Delta vs. Upstream

| Capability | Upstream Pixelle-Video | This Agent |
|-----------|----------------------|-----------|
| SOTA model support | Fixed model | CogVideoX + AnimateDiff + Wan2.1 switchable |
| Quality metrics | None | FVD, CLIP-score, PSNR, SSIM automated |
| Research awareness | Static | Daily ArXiv crawl → SECOND-KNOWLEDGE-BRAIN.md |
| Improvement proposals | None | LLM synthesis of latest papers → ranked proposals |
| Benchmark comparison | None | Before/after Markdown report with quality gates |
| API interface | Script-based | FastAPI REST + CLI |
