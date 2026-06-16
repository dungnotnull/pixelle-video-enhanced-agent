# Test Scenarios — Pixelle-Video Enhanced Agent

## Scenario 1: Golden Path — Text Prompt → CogVideoX → Quality Gate Pass

**Trigger:** `POST /generate` with a well-formed text prompt.

**Input:**
```json
{
  "prompt": "A golden sunset over the ocean with gentle waves",
  "num_frames": 49,
  "num_inference_steps": 50,
  "guidance_scale": 6.0,
  "backend": "auto"
}
```

**Expected behavior:**
1. MediaIngestor validates prompt (≤512 tokens) ✅
2. VideoGenerator selects CogVideoX-5b (VRAM ≥ 18GB) or AnimateDiff (fallback)
3. Video generated in under 5 minutes; output.mp4 ≥ 8 frames
4. QualityAnalyzer computes CLIP-score ≥ 0.20
5. Quality gate passes; video delivered

**Expected output fields:**
- `success: true`
- `output_path`: valid .mp4 file path
- `quality_report.clip_score` ≥ 0.20
- `quality_report.passes_gate: true`
- `retries: 0`

---

## Scenario 2: Quality Gate Failure → Improvement Proposals Generated

**Trigger:** Generate with a very short/generic prompt; CLIP-score expected to be low.

**Input:**
```json
{
  "prompt": "video",
  "num_frames": 8,
  "apply_improvements": true
}
```

**Expected behavior:**
1. VideoGenerator produces output with low CLIP-score (< 0.20)
2. ImprovementProposer retrieves papers from SECOND-KNOWLEDGE-BRAIN.md
3. Returns ≥ 3 proposals, each with a valid `doi` (arXiv URL or DOI)
4. At least 1 retry attempted with patched parameters

**Expected output fields:**
- `quality_report.passes_gate: false`
- `proposals` list length ≥ 3
- Each proposal has non-empty `doi` field with valid URL pattern
- `retries` ≥ 1

---

## Scenario 3: AnimateDiff Fallback When CogVideoX OOM

**Trigger:** System has < 18GB VRAM; agent must auto-select AnimateDiff.

**Input:**
```json
{
  "prompt": "A cat playing with a ball of yarn",
  "backend": "auto"
}
```

**Expected behavior:**
1. `_get_available_vram_gb()` returns < 18.0 GB
2. VideoGenerator auto-selects AnimateDiff backend
3. Generation succeeds with AnimateDiff
4. `backend_used` field in response is "animatediff"

**Expected output fields:**
- `success: true`
- `backend_used: "animatediff"`
- `warnings` may contain "AnimateDiff used as fallback"

---

## Scenario 4: Reference Video PSNR Computation

**Trigger:** `POST /benchmark` comparing two real video files with a prompt.

**Input:**
```json
{
  "baseline_video_path": "tests/fixtures/baseline.mp4",
  "improved_video_path": "tests/fixtures/improved.mp4",
  "prompt": "A person walking in a park"
}
```

**Expected behavior:**
1. QualityAnalyzer extracts frames from both videos
2. PSNR computed correctly (deterministic for identical videos: ∞)
3. CLIP-score computed for both videos
4. Delta computed; BenchmarkReport Markdown written to data/benchmarks/

**Expected output fields:**
- `baseline_metrics.psnr_db`: numeric value (or N/A if videos identical)
- `delta.clip_score.absolute`: float
- `markdown_path`: valid file path
- `narrative`: non-empty string

---

## Scenario 5: Daily ArXiv Paper Crawl — Deduplication Works

**Trigger:** `POST /knowledge/update` called twice in succession.

**Expected behavior:**
1. First call: fetches papers from ArXiv; adds N new entries to SECOND-KNOWLEDGE-BRAIN.md
2. Second call: all fetched papers already in SQLite `knowledge_hashes` table
3. Second call: 0 new entries added
4. Both calls return valid JSON with `papers_added` field

**Expected output for 2nd call:**
```json
{
  "papers_fetched": 10,
  "papers_after_dedup": 0,
  "papers_added": 0
}
```

---

## Scenario 6: All LLM Providers Unavailable — Fallback Proposals

**Trigger:** `POST /proposals` with all API keys missing/invalid.

**Input:**
```json
{
  "fvd": 350.0,
  "clip_score": 0.15,
  "issues": ["CLIP-score below threshold"]
}
```

**Expected behavior:**
1. Claude API fails (no key)
2. OpenAI API fails (no key)
3. Ollama times out (not running)
4. ImprovementProposer falls back to hardcoded `FALLBACK_PROPOSALS`
5. Returns 3 proposals with valid arXiv URLs

**Expected output:**
- `proposals` length == 3
- Each proposal `is_cited: true`
- Each `doi` matches `https://arxiv.org/abs/...` pattern

---

## Scenario 7: Benchmark Comparison Report — Markdown Generated

**Trigger:** CLI `benchmark` command comparing two video paths.

**Input:**
```bash
python -m agent.main benchmark baseline.mp4 improved.mp4 "A dog running on a beach"
```

**Expected behavior:**
1. Both videos analyzed with QualityAnalyzer
2. Delta computed for FVD, CLIP-score, PSNR
3. Quality gates evaluated (FVD ≥5% improvement = PASS)
4. Markdown report written to `data/benchmarks/benchmark_{id}.md`
5. Report contains: header, metric table, gate results, narrative

**Expected output fields:**
- `markdown_path`: file exists at returned path
- `gate_results`: list with at least 1 entry
- `narrative`: ≥ 2 sentences

---

## Scenario 8: REST API Full Integration Test

**Trigger:** Sequence of REST API calls simulating a full user workflow.

**Steps:**
1. `GET /health` → `{"status": "ok"}`
2. `POST /generate` → session_id + output_path
3. `GET /sessions` → list includes just-created session
4. `POST /proposals` with metrics from step 2 → ≥ 3 proposals
5. `POST /benchmark` comparing before/after → overall_pass field present
6. `GET /cost` → total_cost_usd ≥ 0.0
7. `GET /metrics` → Prometheus text format with `pixelle_generations_total`

**Expected behavior:** All 7 steps return 200 OK with valid JSON (or text/plain for /metrics).
