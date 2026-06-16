# SECOND-KNOWLEDGE-BRAIN.md — Pixelle-Video Enhanced Agent
## Domain: AI Video Generation & Editing

> **Self-improving knowledge base.** Updated daily by `tools/knowledge_updater.py`.
> The longer this agent runs, the more accurate and capable its improvement proposals become.

---

## Core Concepts & Frameworks

### Video Generation Fundamentals
- **Diffusion Models for Video:** Extend image diffusion (DDPM/DDIM) to temporal dimension via 3D U-Net or transformer backbone. Key challenge: maintaining temporal coherence across frames.
- **Latent Video Diffusion:** Operate in compressed latent space (VAE encoder) rather than pixel space; reduces compute by 8–16× while preserving perceptual quality (see LDM, AnimateDiff).
- **Motion Modeling:** Explicit motion conditioning via optical flow, motion adapters (AnimateDiff), or temporal attention modules trained on video datasets.
- **Quality Metrics:**
  - **FVD (Fréchet Video Distance):** Fréchet distance between I3D feature distributions of real vs. generated videos. Lower = better. Standard: < 100 excellent, < 200 good, > 400 poor.
  - **CLIP-score:** Cosine similarity between CLIP embeddings of video frames and text prompt. Range [0,1]; typical good range ≥ 0.28.
  - **PSNR:** Pixel-level fidelity vs. reference video. > 30 dB good; > 35 dB excellent.
  - **SSIM:** Structural similarity; range [0,1]; > 0.85 good.
- **Text-to-Video vs. Image-to-Video:** T2V uses pure text conditioning; I2V uses first/last frame(s) as anchor; both use diffusion denoising over latent video tensors.

### Architecture Patterns
- **Cascaded Generation:** Generate low-resolution (256×256) video first, then temporal super-resolution (TSR) upscaling to target resolution.
- **DiT (Diffusion Transformer):** Replace U-Net backbone with transformer for better scaling; used in CogVideoX, Open-Sora, and HunyuanVideo.
- **Motion Adapter Pattern:** Freeze image model weights; train lightweight temporal adapter (AnimateDiff approach); enables reuse of SD-1.5/XL fine-tuned models.
- **VAE Temporal Compression:** Compress both spatial (8×) and temporal (4× CogVideoX, 8× Wan2.1) for efficient latent-space generation.

---

## Key Research Papers

| Title | Authors | Year | Venue | DOI/Link | Key Finding | Relevance |
|-------|---------|------|-------|----------|-------------|-----------|
| Align your Latents: High-Resolution Video Synthesis with Latent Diffusion Models | Blattmann et al. | 2023 | CVPR | https://arxiv.org/abs/2304.08818 | First practical LDM for HD video; pseudo-3D U-Net temporal layers | Foundation for all latent video diffusion |
| AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning | Guo et al. | 2023 | ICLR | https://arxiv.org/abs/2307.04725 | Motion module adapter; reuses SD weights; training-free personalization | AnimateDiff fallback backbone |
| CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer | Yang et al. | 2024 | arXiv | https://arxiv.org/abs/2408.06072 | 3D full attention DiT; expert transformer; VBench SOTA 2024-Q4 | Primary generation backbone |
| Wan: Open and Advanced Large-Scale Video Generative Models | Wan team | 2025 | arXiv | https://arxiv.org/abs/2503.20314 | 1.3B/14B video DiT; temporal VAE 4× compression; multilingual | Wan2.1 alternative backend |
| Make-A-Video: Text-to-Video Generation without Text-Video Data | Singer et al. | 2022 | arXiv | https://arxiv.org/abs/2209.14430 | Spatiotemporal modules extending T2I; no paired text-video training needed | Foundational temporal attention design |
| VideoLDM: Latent Diffusion Models for High-Resolution Video Synthesis | Blattmann et al. | 2023 | CVPR | https://arxiv.org/abs/2304.08818 | Temporal layer fine-tuning strategy; keyframe + interpolation pipeline | Cascaded generation reference |
| Imagen Video: High Definition Video Generation with Diffusion Models | Ho et al. | 2022 | arXiv | https://arxiv.org/abs/2210.02303 | 7-stage cascaded video diffusion; spatial+temporal super-resolution | Cascaded architecture motivation |
| NUWA-XL: Diffusion over Diffusion for Extremely Long Video Generation | Yin et al. | 2023 | ACL | https://arxiv.org/abs/2303.12346 | Coarse-to-fine diffusion hierarchy; enables arbitrarily long video generation | Long video generation reference |
| Emu Video: Factorizing Text-to-Video Generation by Explicit Image Conditioning | Girdhar et al. | 2023 | CVPR | https://arxiv.org/abs/2311.10709 | Image conditioning improves T2V quality significantly | I2V conditioning technique |
| Open-Sora: Democratizing Efficient Video Production for All | Zheng et al. | 2024 | arXiv | https://arxiv.org/abs/2412.00131 | Open-source video DiT with full training code; scalable to 1080p | Open-source DiT reference |
| HunyuanVideo: A Systematic Framework for Large Video Generation Model Training | Kong et al. | 2024 | arXiv | https://arxiv.org/abs/2412.03603 | 13B DiT; unified image-video training; SOTA on VBench Dec 2024 | SOTA comparison baseline |
| VBench: Comprehensive Benchmark Suite for Video Generative Models | Huang et al. | 2023 | CVPR | https://arxiv.org/abs/2311.17982 | 16-dimension eval framework for T2V; industry-standard benchmark | FVD/CLIP benchmark reference |
| CLIP: Learning Transferable Visual Models from Natural Language Supervision | Radford et al. | 2021 | ICML | https://arxiv.org/abs/2103.00020 | Contrastive pre-training on 400M pairs; enables CLIP-score metric | CLIP-score metric backbone |
| Fréchet Video Distance: A Reliable Metric for Evaluating Video Generation Models | Unterthiner et al. | 2019 | arXiv | https://arxiv.org/abs/1812.01717 | I3D-based FVD metric; correlation with human judgment 0.85 | FVD evaluation metric |
| EvalCrafter: Benchmarking and Evaluating Large Video Generation Models | Liu et al. | 2023 | arXiv | https://arxiv.org/abs/2310.11440 | 700 prompts, 17 metrics, 4 dimensions; better human correlation than FVD alone | Comprehensive evaluation reference |

---

## State-of-the-Art Models

| Model | HuggingFace ID | Task | Key Metric | Date |
|-------|---------------|------|-----------|------|
| CogVideoX-5b | THUDM/CogVideoX-5b | T2V, I2V | VBench 82.1 | 2024-08 |
| CogVideoX-2b | THUDM/CogVideoX-2b | T2V (lightweight) | VBench 79.4 | 2024-08 |
| AnimateDiff v1.5 | guoyww/animatediff-motion-adapter-v1-5-2 | Motion-conditioned T2V | EvalCrafter 73.2 | 2023-11 |
| Wan2.1-T2V-1.3B | Wan-AI/Wan2.1-T2V-1.3B | T2V fast | VBench 80.1 | 2025-03 |
| Open-Sora v1.2 | hpcai-tech/Open-Sora | T2V open | VBench 79.8 | 2024-12 |
| CLIP ViT-L/14 | openai/clip-vit-large-patch14 | Visual-text alignment | CLIP-score standard | 2021-01 |
| BGE-large-en-v1.5 | BAAI/bge-large-en-v1.5 | Paper embedding | MTEB 64.23 | 2024-01 |

---

## LLM Prompt Patterns

### Pattern 1: Improvement Proposal Synthesis
```
system: You are a video AI research engineer specializing in diffusion-based video generation.
user: Given these papers and current metrics, propose 5 improvements.
Papers: {papers_json}
Metrics: FVD={fvd}, CLIP-score={clip}, PSNR={psnr}
Return JSON array: [{"title","rationale","expected_gain","doi","implementation_hint"}]
Each proposal MUST cite a DOI or arXiv URL from the provided papers.
```

### Pattern 2: Benchmark Narrative
```
system: You are a technical writer for AI system benchmarks.
user: Write 3 sentences summarizing this video generation benchmark:
Baseline: FVD={b_fvd}, CLIP={b_clip}, PSNR={b_psnr}
After: FVD={i_fvd}, CLIP={i_clip}, PSNR={i_psnr}
Changes: {changes}
Focus on the most significant improvement and practical impact.
```

### Pattern 3: Paper Relevance Scoring
```
system: You are a video AI expert. Score paper relevance to video quality improvement.
user: Paper: {title} | Abstract: {abstract}
Context: Current challenge is {challenge}.
Return JSON: {"relevance_score": 0.0-1.0, "applicable_techniques": ["..."]}
```

### Pattern 4: Generation Parameter Optimization
```
system: You are a diffusion model expert. Given quality issues, suggest parameter changes.
user: Quality issues: {issues_list}
Current params: {params_json}
Suggest 3 parameter adjustments to address these issues.
Return JSON: {"adjustments": [{"param", "old_value", "new_value", "reason"}]}
```

---

## Authoritative Data Sources

| Source | URL | Update Frequency | Content Type |
|--------|-----|-----------------|-------------|
| ArXiv cs.CV | https://arxiv.org/list/cs.CV/recent | Daily | Video generation papers |
| ArXiv cs.MM | https://arxiv.org/list/cs.MM/recent | Daily | Multimedia processing papers |
| Semantic Scholar API | https://api.semanticscholar.org/graph/v1 | Daily | Citation network, abstracts |
| Papers with Code | https://paperswithcode.com/task/video-generation | Daily | SOTA leaderboard |
| HuggingFace Papers | https://huggingface.co/papers | Daily | New model releases |
| VBench Leaderboard | https://vchitect.github.io/VBench-project/ | Weekly | Model rankings |
| CVPR Proceedings | https://cvpr.thecvf.com/ | Annual | Top CV papers |
| NeurIPS Proceedings | https://papers.nips.cc/ | Annual | Top ML papers |
| ICLR OpenReview | https://openreview.net/ | Annual | ML + video AI papers |

---

## Self-Update Protocol

```yaml
knowledge_updater:
  schedule: "0 6 * * *"  # daily at 06:00
  sources:
    arxiv:
      categories: ["cs.CV", "cs.MM"]
      max_results_per_query: 50
      queries:
        - "video generation diffusion"
        - "text-to-video synthesis"
        - "video quality evaluation FVD"
        - "temporal video diffusion transformer"
        - "video diffusion model improvement"
    semantic_scholar:
      queries:
        - "video generation diffusion model"
        - "text to video synthesis 2024"
        - "video quality metric FVD CLIP"
        - "video diffusion transformer"
        - "temporal coherence video generation"
      max_results: 20
    papers_with_code:
      task: "video-generation"
      top_n: 10
  scoring:
    recency_weight: 0.6   # papers from last 90 days score highest
    relevance_weight: 0.4 # keyword match to video generation domain
    recency_window_days: 90
  deduplication:
    method: "sha256"
    field: "doi_or_arxiv_id"
  output:
    file: "SECOND-KNOWLEDGE-BRAIN.md"
    section: "Key Research Papers"
    max_new_entries_per_run: 20
```

---

## Knowledge Update Log

| Date | New Papers Added | Sources Crawled | Notes |
|------|-----------------|----------------|-------|
| 2026-06-11 | 15 (seed) | Manual | Initial seed from literature review: LDM/AnimateDiff/CogVideoX/Wan2.1/Make-A-Video/VideoLDM/Imagen-Video/NUWA-XL/Emu-Video/Open-Sora/HunyuanVideo/VBench/CLIP/FVD/EvalCrafter |
