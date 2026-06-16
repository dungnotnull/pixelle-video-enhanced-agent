# PROJECT-detail.md — Pixelle-Video Enhanced Agent

## Executive Summary

Pixelle-Video Enhanced is an AI sidecar agent that forks AIDC-AI/Pixelle-Video and adds:
1. **SOTA video generation backbone** — CogVideoX-5b (primary), AnimateDiff v1.5 (fallback), Wan2.1 (config-switchable)
2. **Automated quality evaluation** — FVD, CLIP-score, PSNR, SSIM with quality-gate enforcement
3. **LLM-guided improvement proposals** — daily paper crawler synthesized by Claude into ranked actionable upgrades
4. **Self-improving knowledge base** — `SECOND-KNOWLEDGE-BRAIN.md` grows daily with new video AI research

The agent runs as a Python FastAPI service alongside the upstream Pixelle-Video pipeline, never modifying upstream code.

---

## Problem Statement

AI video generation is a fast-moving field where new SOTA models (CogVideoX, Wan2.1, HunyuanVideo) emerge weekly. Without automated quality benchmarking and research tracking, a deployed system becomes outdated within weeks. This agent solves:
- **Quality blindness** — no automatic way to know if a generated video is good
- **Research lag** — no mechanism to discover and apply paper-backed improvements
- **Model lock-in** — no easy way to swap generation backbones without code changes
- **Proposal quality** — human proposals lack the breadth and recency of daily ArXiv crawls

---

## Target Users & Use Cases

| User | Trigger | Agent Action |
|------|---------|-------------|
| Video creator | POST /generate with text prompt | Generate video → score quality → deliver if passes gate |
| ML researcher | POST /benchmark | Run FVD/CLIP-score baseline, produce comparison report |
| Engineer | POST /proposals | Retrieve latest papers → LLM synthesis → ranked improvement list |
| Ops team | Cron job (daily) | Crawl ArXiv → append new papers → update knowledge base |

---

## Agent Architecture

```
Text Prompt / Reference Video / Image
              ↓
   ┌─────────────────────────────────────────────────────────────────┐
   │  Orchestrator (agent/orchestrator.py)                           │
   │  ┌──────────────┐  ┌─────────────────┐  ┌──────────────────┐   │
   │  │  MediaIngestor│→ │  VideoGenerator  │→ │  QualityAnalyzer  │  │
   │  └──────────────┘  └─────────────────┘  └──────────────────┘   │
   │         ↕                  ↕                      ↕             │
   │  ┌─────────────────────────────────────────────────────────┐    │
   │  │  BenchmarkRunner  │  ImprovementProposer  │  Memory     │    │
   │  └─────────────────────────────────────────────────────────┘    │
   └─────────────────────────────────────────────────────────────────┘
              ↓                ↓                    ↓
         LLM API          HuggingFace          External APIs
       (llm_client)    (hf_model_manager)    (ArXiv, S2, PwC)
              ↓
       Final Video Artifact + Quality Report
```

---

## Full Module Catalog

### `agent/modules/media_ingestor.py`
**Responsibility:** Validate and preprocess all input media before generation.
**Inputs:** File path (video/image), text prompt string, generation parameters dict
**Outputs:** `MediaInput` dataclass (validated prompt, frames list, metadata)
**Tools called:** FFprobe (video metadata), PIL (image loading), tiktoken (prompt length)
**Quality gate:** Prompt ≤ 512 tokens; input video ≥ 1 frame; resolution within supported range

### `agent/modules/video_generator.py`
**Responsibility:** Generate video using SOTA diffusion models with automatic fallback chain.
**Inputs:** `MediaInput` dataclass, model choice (cogvideox / animatediff / wan21 / auto)
**Outputs:** `GenerationResult` dataclass (output path, frames, generation params used, latency_ms)
**Tools called:** `hf_model_manager.py` (CogVideoX/AnimateDiff loading), FFmpeg (frame assembly)
**Quality gate:** Output ≥ 8 frames; no corrupt frames (black/white detection); duration ≥ 1s

### `agent/modules/quality_analyzer.py`
**Responsibility:** Compute FVD, CLIP-score, PSNR, and SSIM for generated videos.
**Inputs:** Generated video path, reference video path (optional), text prompt
**Outputs:** `QualityReport` dataclass (fvd, clip_score, psnr, ssim, per_frame_scores, issues)
**Tools called:** `hf_model_manager.py` (CLIP-ViT), torchvision (I3D for FVD), cv2 (PSNR/SSIM)
**Quality gate:** CLIP-score ≥ 0.20 (text alignment); PSNR ≥ 25 dB vs. reference (if provided)

### `agent/modules/improvement_proposer.py`
**Responsibility:** Retrieve latest video AI papers and synthesize LLM-backed improvement proposals.
**Inputs:** Current quality metrics, domain context, top-K papers from SECOND-KNOWLEDGE-BRAIN.md
**Outputs:** `ImprovementProposal` list (title, rationale, expected_gain, doi, implementation_hint)
**Tools called:** `hf_model_manager.py` (BGE-large embedding, reranker), `llm_client.py` (Claude synthesis)
**Quality gate:** Each proposal must cite ≥ 1 DOI/arXiv URL; proposals ranked by expected_gain

### `agent/modules/benchmark_runner.py`
**Responsibility:** Compare baseline vs. post-improvement metrics; produce Markdown benchmark report.
**Inputs:** Baseline `QualityReport`, post-improvement `QualityReport`, proposals applied
**Outputs:** `BenchmarkReport` dataclass (delta dict, gate_results, narrative, markdown_path)
**Tools called:** `llm_client.py` (narrative generation)
**Quality gate:** FVD improvement ≥ 5% OR CLIP-score improvement ≥ 0.01 to mark proposal as successful

---

## HuggingFace Model Selection

| Model | Task | Benchmark Score | Why Chosen vs. Alternatives |
|-------|------|----------------|----------------------------|
| `THUDM/CogVideoX-5b` | Text/image-to-video generation | VBench 82.1 (2024-Q4 SOTA) | Best open-source video quality; Apache-2.0 license |
| `guoyww/animatediff-motion-adapter-v1-5-2` | Motion-conditioned video fallback | EvalCrafter 73.2 | Lightweight; works on 12GB VRAM |
| `openai/clip-vit-large-patch14` | CLIP-score text-video alignment | CLIP ViT-L/14; standard reference | Same variant used in all published CLIP-score evals |
| `BAAI/bge-large-en-v1.5` | Paper embedding / dense retrieval | MTEB 64.23 (#1 English 1B) | Best dense retrieval; outperforms E5, GTE |
| `BAAI/bge-reranker-large` | Cross-encoder proposal reranking | BEIR 0.647 | Best reranker on BEIR; 10x smaller than full encoder |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast semantic similarity | STSB 88.9 | 80ms/batch CPU; good proxy for CLIP relevance |
| `facebook/bart-large-cnn` | Abstract summarization | ROUGE-2 21.28 | Standard summarization; outperforms PEGASUS on CNNDM |

---

## LLM API Integration Spec

### Provider Chain
```
Primary:  claude-opus-4-8       (long-context multi-paper synthesis, ≤200K tokens)
Fallback: gpt-4o                (multimodal frame analysis, structured JSON)
Offline:  ollama/llama3         (privacy mode, high-volume batch tasks)
```

### Prompt Templates

**1. Improvement Synthesis Prompt**
```
You are a video AI research engineer. Given these recent papers:
{papers_json}

And these current quality metrics:
FVD={fvd:.1f}, CLIP-score={clip:.4f}, PSNR={psnr:.1f} dB

Propose 5 concrete improvement actions in JSON array format:
[{"title": "...", "rationale": "...", "expected_gain": "...", "doi": "...", "implementation_hint": "..."}]

Rules:
- Each proposal MUST cite a DOI or arXiv URL from the provided papers
- expected_gain must be a numeric estimate (e.g., "FVD -15 (8.5% improvement)")
- implementation_hint must reference a specific HuggingFace model or code change
```

**2. Benchmark Narrative Prompt**
```
Write a 3-sentence technical summary of this video generation benchmark result:
Baseline: FVD={b_fvd:.1f}, CLIP={b_clip:.4f}, PSNR={b_psnr:.1f}
Improved: FVD={i_fvd:.1f}, CLIP={i_clip:.4f}, PSNR={i_psnr:.1f}
Changes applied: {changes}
Focus on the most significant metric improvement and its practical impact.
```

### Token Budget
- Improvement synthesis: ~4000 tokens input / ~800 tokens output
- Benchmark narrative: ~500 tokens input / ~200 tokens output
- Daily paper summarization: ~2000 tokens input / ~400 tokens output per paper

---

## E2E Execution Flow

```
Step 1: Receive request (POST /generate or CLI generate command)
        → MediaIngestor.ingest() validates prompt/media

Step 2: Select generation model
        → VideoGenerator.select_model() checks config + available VRAM
        → Default: CogVideoX-5b; fallback: AnimateDiff; offline: Wan2.1

Step 3: Generate video
        → VideoGenerator.generate() calls HFModelManager
        → FFmpeg assembles frames → output .mp4

Step 4: Quality evaluation
        → QualityAnalyzer.analyze(output, reference, prompt)
        → Compute CLIP-score (CLIP-ViT), PSNR/SSIM (cv2), FVD (I3D)

Step 5: Quality gate check
        → If CLIP-score < 0.20 → log failure → ask ImprovementProposer for patch

Step 6: Improvement proposals (on quality gate failure or explicit request)
        → ImprovementProposer.propose() retrieves top-10 papers from SECOND-KNOWLEDGE-BRAIN.md
        → BGE-large embeds papers + metrics context
        → BGE-reranker reranks to top-5
        → BART summarizes each paper abstract
        → Claude synthesizes 5 concrete proposals with citations

Step 7: Apply proposal (optional: --apply flag)
        → Parse proposal implementation_hint → adjust generation params
        → Re-run Step 3-4 with patched params (max 3 retries)

Step 8: Benchmark comparison
        → BenchmarkRunner.compare(baseline_report, new_report)
        → Compute FVD/CLIP/PSNR deltas
        → Evaluate quality gates (FVD ≥ 5% improvement for success)
        → LLM generates 3-sentence narrative
        → Write Markdown report to data/benchmarks/

Step 9: Persist results
        → MemoryManager.save_generation_session()
        → MemoryManager.log_llm_cost()

Step 10: Return response
        → JSON: {output_path, quality_report, proposals, benchmark_path, cost_usd}
```

---

## `SECOND-KNOWLEDGE-BRAIN.md` Integration

- **Self-update protocol:** Daily at 06:00 via APScheduler CronTrigger
- **Sources:** ArXiv cs.CV + cs.MM XML API, Semantic Scholar graph API, Papers with Code video-generation leaderboard
- **Scoring:** recency_score × 0.6 + relevance_score × 0.4 (90-day window for recency)
- **Deduplication:** SHA256 hash of DOI/arXiv ID stored in SQLite `knowledge_hashes` table
- **Format:** Markdown table row appended to Key Research Papers section

---

## Quality Gates

| Gate | Threshold | Action on Failure |
|------|-----------|-----------------|
| Prompt length | ≤ 512 tokens | Reject with error |
| Output frames | ≥ 8 frames | Retry generation |
| CLIP-score | ≥ 0.20 | Trigger improvement proposal |
| PSNR (with reference) | ≥ 25 dB | Log warning, flag in report |
| FVD improvement | ≥ 5% delta | Mark proposal as successful |
| Benchmark narrative | Non-empty string | Use template fallback |
| Knowledge update | ≥ 1 new paper/day | Warn in logs |

---

## Test Scenarios (summary — see `tests/test-scenarios.md` for full specs)

1. Golden path: text prompt → CogVideoX → CLIP-score ≥ 0.20 → delivery
2. Quality gate failure: low-quality prompt → CLIP-score < 0.20 → proposals generated
3. AnimateDiff fallback: CogVideoX OOM → AnimateDiff used transparently
4. Reference video PSNR: upload reference → compute PSNR correctly
5. Daily paper crawl: ArXiv returns 10 papers → 8 new (2 dupes skipped) → brain updated
6. All LLM providers down: proposals use SECOND-KNOWLEDGE-BRAIN.md fallback templates
7. Benchmark comparison report: baseline vs improved metrics → Markdown report generated
8. REST API integration: POST /generate → 200 JSON with all fields populated

---

## Key Design Decisions

1. **Sidecar pattern** — Zero upstream Pixelle-Video code modifications. AI layer runs as a separate FastAPI service; upstream pipeline called as subprocess or HTTP client.
2. **CogVideoX as primary** — Selected over Wan2.1 and AnimateDiff based on VBench 2024-Q4 leaderboard; switchable via `agent_config.yaml` with zero code changes.
3. **FVD via I3D features** — Industry standard for video quality; same metric used in all major video generation papers (VDM, DDPM-Video, Make-A-Video).
4. **CLIP-score as primary quality gate** — Directly measures text-video alignment, the most important quality dimension for text-to-video generation.
5. **BGE-large + BGE-reranker pipeline** — Two-stage retrieval (bi-encoder ANN + cross-encoder reranking) maximizes proposal relevance while keeping latency under 2s.
6. **Daily crawl over weekly** — Video AI is one of the fastest-moving sub-fields; daily ArXiv updates ensure proposals reflect the latest SOTA within 24 hours.
7. **Max 3 improvement retries** — Prevents infinite loops on pathological prompts; after 3 failures, delivers best result with warning and full proposals list.
