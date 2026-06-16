# Upstream — AIDC-AI/Pixelle-Video

## Pinned Tag
`AIDC-AI/Pixelle-Video` — latest stable tag at fork time (2026-06-11)
GitHub: https://github.com/AIDC-AI/Pixelle-Video

## Sidecar Architecture

This project does **not** modify any upstream Pixelle-Video code. The AI enhancement layer runs as a completely separate FastAPI service (port 7802) that:
1. Wraps Pixelle-Video's video generation pipeline via subprocess or HTTP
2. Adds quality evaluation (FVD, CLIP-score, PSNR, SSIM) on top of any output
3. Provides LLM-guided improvement proposals from daily ArXiv crawls
4. Exposes a superset REST API with all original features + AI capabilities

## Capability Comparison

| Feature | Upstream Pixelle-Video | This Agent |
|---------|----------------------|------------|
| Video generation | ✅ Yes | ✅ Yes (extended) |
| Quality metrics | ❌ None | ✅ FVD, CLIP-score, PSNR, SSIM |
| Model selection | Fixed | ✅ CogVideoX / AnimateDiff / Wan2.1 config-switchable |
| Research awareness | ❌ Static | ✅ Daily ArXiv crawl → SECOND-KNOWLEDGE-BRAIN.md |
| Improvement proposals | ❌ None | ✅ LLM synthesis from latest papers |
| Benchmark comparison | ❌ None | ✅ Before/after Markdown report |
| REST API | ❌ Script-based | ✅ FastAPI 7 endpoints |
| Containerization | ❌ Manual | ✅ docker-compose.yml |
| Cost tracking | ❌ None | ✅ Per-call LLM cost log |

## Improvement Delta

The AI sidecar adds the following quantified improvement targets on top of upstream:

| Target Metric | Method |
|--------------|--------|
| FVD ≤ 180 on VBench standard set | CogVideoX-5b with 100-step inference |
| CLIP-score ≥ 0.28 average | BGE-reranker proposal selection + parameter tuning |
| ≥ 50 papers/month ingested | Daily ArXiv cs.CV + cs.MM + Semantic Scholar crawl |
| 100% proposal citation rate | Mandatory DOI/arXiv URL validation per proposal |

## Upstream Dependencies Used

| Component | Purpose | Integration |
|-----------|---------|-------------|
| Pixelle-Video pipeline | Base video generation | subprocess call or HTTP |
| FFmpeg | Frame extraction, video assembly | subprocess |
| PyTorch | Tensor operations, GPU | Direct Python import |
| Diffusers | CogVideoX/AnimateDiff pipelines | Direct Python import |
