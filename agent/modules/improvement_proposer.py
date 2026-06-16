"""
Improvement proposer: retrieve latest video AI papers from SECOND-KNOWLEDGE-BRAIN.md,
rerank by relevance to current quality issues, then synthesize LLM-backed proposals.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
import logging
_logger = logging.getLogger(__name__)
from typing import List, Optional

BRAIN_FILE = Path(__file__).parents[2] / "SECOND-KNOWLEDGE-BRAIN.md"
CITATION_PATTERN = re.compile(r"(https?://arxiv\.org/abs/\S+|10\.\d{4,}/\S+|https?://doi\.org/\S+)")

PROPOSAL_SYNTHESIS_PROMPT = """\
You are a video AI research engineer specializing in diffusion-based video generation optimization.

Given these recent research papers:
{papers_json}

And these current quality metrics for the Pixelle-Video generation system:
- FVD: {fvd}
- CLIP-score: {clip_score}
- PSNR: {psnr_db} dB
- Quality issues: {issues}

Propose exactly 5 concrete improvement actions in the following JSON array format:
[
  {{
    "title": "Short title of improvement",
    "rationale": "Why this improvement addresses the metrics/issues",
    "expected_gain": "Quantified estimate, e.g. FVD -15 (8% improvement)",
    "doi": "DOI or arXiv URL from the provided papers",
    "implementation_hint": "Specific model ID or code change to implement this"
  }}
]

Rules:
- Each proposal MUST cite a DOI or arXiv URL present in the provided papers list.
- expected_gain must be a numeric estimate referencing FVD, CLIP-score, or PSNR.
- implementation_hint must reference a specific HuggingFace model ID or a concrete code change.
- Return ONLY the JSON array, no markdown fences, no extra text.
"""

FALLBACK_PROPOSALS = [
    {
        "title": "Upgrade to CogVideoX-5b from CogVideoX-2b",
        "rationale": "5B parameter model achieves significantly higher VBench scores (82.1 vs 79.4)",
        "expected_gain": "CLIP-score +0.04, FVD -20 (~11% improvement)",
        "doi": "https://arxiv.org/abs/2408.06072",
        "implementation_hint": "Change cogvideox_model_id to THUDM/CogVideoX-5b in agent_config.yaml",
    },
    {
        "title": "Increase inference steps from 50 to 100",
        "rationale": "More denoising steps improve generation quality at cost of latency",
        "expected_gain": "CLIP-score +0.02, FVD -10 (~5% improvement)",
        "doi": "https://arxiv.org/abs/2304.08818",
        "implementation_hint": "Set num_inference_steps=100 in video generator config",
    },
    {
        "title": "Apply AnimateDiff motion consistency post-processing",
        "rationale": "AnimateDiff motion adapter improves temporal coherence in generated videos",
        "expected_gain": "FVD -25 (~14% improvement from better temporal consistency)",
        "doi": "https://arxiv.org/abs/2307.04725",
        "implementation_hint": "Use guoyww/animatediff-motion-adapter-v1-5-2 as a refinement pass",
    },
]


@dataclass
class ImprovementProposal:
    title: str
    rationale: str
    expected_gain: str
    doi: str
    implementation_hint: str
    relevance_score: float = 0.0
    is_cited: bool = False

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "rationale": self.rationale,
            "expected_gain": self.expected_gain,
            "doi": self.doi,
            "implementation_hint": self.implementation_hint,
            "relevance_score": self.relevance_score,
            "is_cited": self.is_cited,
        }


class ImprovementProposer:
    def __init__(self, hf_model_manager=None, llm_client=None, memory_manager=None):
        self._hf = hf_model_manager
        self._llm = llm_client
        self._memory = memory_manager

    def propose(
        self,
        quality_report_dict: dict,
        top_k: int = 5,
        brain_file: Path = BRAIN_FILE,
    ) -> List[ImprovementProposal]:
        papers = self._retrieve_papers(quality_report_dict, brain_file, top_k=10)

        if not papers:
            return self._fallback_proposals()

        ranked_papers = self._rerank_papers(papers, quality_report_dict)[:top_k]
        summarized = self._summarize_papers(ranked_papers)
        proposals = self._synthesize_with_llm(summarized, quality_report_dict)

        if not proposals:
            return self._fallback_proposals()

        validated = self._validate_citations(proposals)
        return validated

    def _retrieve_papers(
        self, quality_dict: dict, brain_file: Path, top_k: int = 10
    ) -> List[dict]:
        papers = self._parse_papers_table(brain_file)
        if not papers:
            return []

        if self._hf is not None:
            try:
                query = self._build_query(quality_dict)
                paper_texts = [f"{p.get('title', '')} {p.get('key_finding', '')}" for p in papers]
                query_emb = self._hf.encode(query)
                paper_embs = self._hf.encode_batch(paper_texts)
                scores = [float(query_emb @ pe) for pe in paper_embs]
                ranked = sorted(zip(scores, papers), key=lambda x: x[0], reverse=True)
                return [p for _, p in ranked[:top_k]]
            except Exception:
                _logger.warning("Embedding-based paper retrieval failed; falling back to top-K.", exc_info=True)

        return papers[:top_k]

    def _parse_papers_table(self, brain_file: Path) -> List[dict]:
        papers = []
        if not brain_file.exists():
            return papers

        content = brain_file.read_text(encoding="utf-8")
        in_table = False
        header_passed = False

        for line in content.splitlines():
            line = line.strip()
            if "| Title |" in line or "| title |" in line.lower():
                in_table = True
                header_passed = False
                continue
            if in_table and line.startswith("|---"):
                header_passed = True
                continue
            if in_table and header_passed and line.startswith("|"):
                cells = [c.strip() for c in line.split("|")[1:-1]]
                if len(cells) >= 7:
                    papers.append({
                        "title": cells[0],
                        "authors": cells[1],
                        "year": cells[2],
                        "venue": cells[3],
                        "doi": cells[4],
                        "key_finding": cells[5],
                        "relevance": cells[6],
                    })
            elif in_table and line == "":
                in_table = False

        return papers

    def _build_query(self, quality_dict: dict) -> str:
        issues = " ".join(quality_dict.get("issues", []))
        fvd = quality_dict.get("fvd", "unknown")
        clip = quality_dict.get("clip_score", "unknown")
        return f"video generation quality improvement FVD {fvd} CLIP {clip} {issues}"

    def _rerank_papers(self, papers: List[dict], quality_dict: dict) -> List[dict]:
        if self._hf is not None:
            try:
                query = self._build_query(quality_dict)
                paper_texts = [f"{p.get('title', '')} {p.get('key_finding', '')}" for p in papers]
                scores = self._hf.rerank(query, paper_texts)
                ranked = sorted(zip(scores, papers), key=lambda x: x[0], reverse=True)
                return [p for _, p in ranked]
            except Exception:
                _logger.warning("Cross-encoder reranking failed; using keyword fallback.", exc_info=True)

        issues = set(" ".join(quality_dict.get("issues", [])).lower().split())
        scored = []
        for p in papers:
            text = f"{p.get('title', '')} {p.get('key_finding', '')} {p.get('relevance', '')}".lower()
            overlap = sum(1 for kw in issues if kw in text)
            scored.append((overlap, p))
        return [p for _, p in sorted(scored, reverse=True)]

    def _summarize_papers(self, papers: List[dict]) -> List[dict]:
        summarized = []
        for paper in papers:
            abstract = paper.get("key_finding", "")
            if self._hf is not None and len(abstract.split()) > 50:
                try:
                    summary = self._hf.summarize(abstract)
                    paper = {**paper, "key_finding": summary}
                except Exception:
                    _logger.debug("Paper summarization failed; using raw abstract.")
            summarized.append(paper)
        return summarized

    def _synthesize_with_llm(
        self, papers: List[dict], quality_dict: dict
    ) -> List[ImprovementProposal]:
        if self._llm is None:
            return []

        papers_json = json.dumps(papers[:5], indent=2, ensure_ascii=False)
        prompt = PROPOSAL_SYNTHESIS_PROMPT.format(
            papers_json=papers_json,
            fvd=quality_dict.get("fvd", "N/A"),
            clip_score=quality_dict.get("clip_score", "N/A"),
            psnr_db=quality_dict.get("psnr_db", "N/A"),
            issues="; ".join(quality_dict.get("issues", [])),
        )

        try:
            response = self._llm.complete(prompt=prompt, max_tokens=1200)
            raw = response.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            proposals_data = json.loads(raw)

            proposals = []
            for item in proposals_data:
                proposal = ImprovementProposal(
                    title=item.get("title", "Untitled"),
                    rationale=item.get("rationale", ""),
                    expected_gain=item.get("expected_gain", ""),
                    doi=item.get("doi", ""),
                    implementation_hint=item.get("implementation_hint", ""),
                )
                proposals.append(proposal)
            return proposals
        except Exception:
            return []

    def _validate_citations(
        self, proposals: List[ImprovementProposal]
    ) -> List[ImprovementProposal]:
        validated = []
        for p in proposals:
            has_citation = bool(CITATION_PATTERN.search(p.doi))
            p.is_cited = has_citation
            if not has_citation and p.doi:
                # Try to extract URL from doi field
                urls = re.findall(r"https?://\S+", p.doi)
                if urls:
                    p.doi = urls[0]
                    p.is_cited = True
            validated.append(p)
        return validated

    def _fallback_proposals(self) -> List[ImprovementProposal]:
        return [
            ImprovementProposal(
                title=fp["title"],
                rationale=fp["rationale"],
                expected_gain=fp["expected_gain"],
                doi=fp["doi"],
                implementation_hint=fp["implementation_hint"],
                relevance_score=0.5,
                is_cited=True,
            )
            for fp in FALLBACK_PROPOSALS
        ]