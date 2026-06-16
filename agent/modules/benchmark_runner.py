"""
Benchmark runner: compare baseline vs. post-improvement quality metrics,
evaluate quality gates, generate LLM narrative, and produce Markdown report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import logging
_logger = logging.getLogger(__name__)
from typing import Optional, List

FVD_IMPROVEMENT_THRESHOLD = 0.05   # 5% relative improvement
CLIP_IMPROVEMENT_THRESHOLD = 0.01  # absolute CLIP-score improvement
PSNR_IMPROVEMENT_THRESHOLD = 1.0   # dB improvement

BENCHMARK_NARRATIVE_PROMPT = """\
You are a technical writer for AI video generation systems. Write exactly 3 sentences
summarizing this benchmark result. Focus on the most significant metric improvement
and its practical impact on video quality.

Baseline metrics: FVD={b_fvd}, CLIP-score={b_clip:.4f}, PSNR={b_psnr}
After improvement: FVD={i_fvd}, CLIP-score={i_clip:.4f}, PSNR={i_psnr}
Changes applied: {changes}
"""


@dataclass
class GateResult:
    gate_name: str
    passed: bool
    baseline_value: Optional[float]
    improved_value: Optional[float]
    threshold: float
    description: str


@dataclass
class BenchmarkReport:
    session_id: str
    timestamp: str
    baseline_metrics: dict
    improved_metrics: dict
    delta: dict
    gate_results: List[GateResult]
    overall_pass: bool
    narrative: str
    proposals_applied: List[str]
    markdown_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "baseline_metrics": self.baseline_metrics,
            "improved_metrics": self.improved_metrics,
            "delta": self.delta,
            "gate_results": [
                {
                    "gate_name": g.gate_name,
                    "passed": g.passed,
                    "baseline_value": g.baseline_value,
                    "improved_value": g.improved_value,
                    "description": g.description,
                }
                for g in self.gate_results
            ],
            "overall_pass": self.overall_pass,
            "narrative": self.narrative,
            "proposals_applied": self.proposals_applied,
        }


class BenchmarkRunner:
    def __init__(self, llm_client=None, output_dir: str = "data/benchmarks"):
        self._llm = llm_client
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def compare(
        self,
        baseline: dict,
        improved: dict,
        proposals_applied: Optional[List[str]] = None,
        session_id: Optional[str] = None,
    ) -> BenchmarkReport:
        proposals_applied = proposals_applied or []
        session_id = session_id or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        timestamp = datetime.utcnow().isoformat()

        delta = self._compute_delta(baseline, improved)
        gate_results = self._evaluate_gates(baseline, improved, delta)
        overall_pass = all(g.passed for g in gate_results)

        narrative = self._generate_narrative(baseline, improved, proposals_applied)

        report = BenchmarkReport(
            session_id=session_id,
            timestamp=timestamp,
            baseline_metrics=baseline,
            improved_metrics=improved,
            delta=delta,
            gate_results=gate_results,
            overall_pass=overall_pass,
            narrative=narrative,
            proposals_applied=proposals_applied,
        )

        md_path = self._write_markdown(report)
        report.markdown_path = str(md_path)

        return report

    def _compute_delta(self, baseline: dict, improved: dict) -> dict:
        delta = {}
        for key in ["fvd", "clip_score", "psnr_db", "ssim"]:
            b_val = baseline.get(key)
            i_val = improved.get(key)
            if b_val is not None and i_val is not None and b_val != 0:
                abs_delta = i_val - b_val
                rel_delta = abs_delta / abs(b_val)
                delta[key] = {
                    "absolute": round(abs_delta, 4),
                    "relative_pct": round(rel_delta * 100, 2),
                    "improved": abs_delta < 0 if key == "fvd" else abs_delta > 0,
                }
            elif b_val is not None and i_val is not None:
                delta[key] = {"absolute": i_val - b_val, "relative_pct": 0.0, "improved": False}
        return delta

    def _evaluate_gates(
        self, baseline: dict, improved: dict, delta: dict
    ) -> List[GateResult]:
        results = []

        fvd_delta = delta.get("fvd", {})
        if fvd_delta:
            rel = fvd_delta.get("relative_pct", 0.0)
            passed = rel <= -(FVD_IMPROVEMENT_THRESHOLD * 100)  # negative = FVD decreased = good
            results.append(GateResult(
                gate_name="FVD_IMPROVEMENT",
                passed=passed,
                baseline_value=baseline.get("fvd"),
                improved_value=improved.get("fvd"),
                threshold=FVD_IMPROVEMENT_THRESHOLD * 100,
                description=f"FVD improved by {abs(rel):.1f}% (threshold: {FVD_IMPROVEMENT_THRESHOLD*100:.0f}%)",
            ))

        clip_delta = delta.get("clip_score", {})
        if clip_delta:
            abs_d = clip_delta.get("absolute", 0.0)
            passed = abs_d >= CLIP_IMPROVEMENT_THRESHOLD
            results.append(GateResult(
                gate_name="CLIP_SCORE_IMPROVEMENT",
                passed=passed,
                baseline_value=baseline.get("clip_score"),
                improved_value=improved.get("clip_score"),
                threshold=CLIP_IMPROVEMENT_THRESHOLD,
                description=f"CLIP-score improved by {abs_d:.4f} (threshold: {CLIP_IMPROVEMENT_THRESHOLD})",
            ))

        psnr_delta = delta.get("psnr_db", {})
        if psnr_delta:
            abs_d = psnr_delta.get("absolute", 0.0)
            passed = abs_d >= PSNR_IMPROVEMENT_THRESHOLD
            results.append(GateResult(
                gate_name="PSNR_IMPROVEMENT",
                passed=passed,
                baseline_value=baseline.get("psnr_db"),
                improved_value=improved.get("psnr_db"),
                threshold=PSNR_IMPROVEMENT_THRESHOLD,
                description=f"PSNR improved by {abs_d:.1f} dB (threshold: {PSNR_IMPROVEMENT_THRESHOLD} dB)",
            ))

        clip_score = improved.get("clip_score")
        if clip_score is not None:
            results.append(GateResult(
                gate_name="CLIP_SCORE_ABSOLUTE",
                passed=clip_score >= 0.20,
                baseline_value=baseline.get("clip_score"),
                improved_value=clip_score,
                threshold=0.20,
                description=f"Final CLIP-score {clip_score:.4f} ≥ 0.20 threshold",
            ))

        return results

    def _generate_narrative(
        self, baseline: dict, improved: dict, proposals_applied: List[str]
    ) -> str:
        if self._llm is not None:
            try:
                prompt = BENCHMARK_NARRATIVE_PROMPT.format(
                    b_fvd=f"{baseline.get('fvd', 'N/A'):.1f}" if baseline.get("fvd") else "N/A",
                    b_clip=baseline.get("clip_score", 0.0) or 0.0,
                    b_psnr=f"{baseline.get('psnr_db', 'N/A'):.1f}" if baseline.get("psnr_db") else "N/A",
                    i_fvd=f"{improved.get('fvd', 'N/A'):.1f}" if improved.get("fvd") else "N/A",
                    i_clip=improved.get("clip_score", 0.0) or 0.0,
                    i_psnr=f"{improved.get('psnr_db', 'N/A'):.1f}" if improved.get("psnr_db") else "N/A",
                    changes="; ".join(proposals_applied) if proposals_applied else "parameter tuning",
                )
                response = self._llm.complete(prompt=prompt, max_tokens=300)
                if response and len(response.strip()) > 20:
                    return response.strip()
            except Exception:
                _logger.warning("LLM narrative generation failed; using fallback.", exc_info=True)

        return self._fallback_narrative(baseline, improved)

    def _fallback_narrative(self, baseline: dict, improved: dict) -> str:
        fvd_b = baseline.get("fvd")
        fvd_i = improved.get("fvd")
        clip_b = baseline.get("clip_score")
        clip_i = improved.get("clip_score")

        parts = []
        if fvd_b and fvd_i:
            delta_pct = (fvd_b - fvd_i) / fvd_b * 100
            direction = "improved" if delta_pct > 0 else "worsened"
            parts.append(f"FVD {direction} by {abs(delta_pct):.1f}% (from {fvd_b:.1f} to {fvd_i:.1f})")
        if clip_b and clip_i:
            direction = "improved" if clip_i > clip_b else "decreased"
            parts.append(f"CLIP-score {direction} from {clip_b:.4f} to {clip_i:.4f}")
        if not parts:
            return "Benchmark completed. Refer to metric table for detailed comparison."
        return " ".join(parts) + ". Quality gates evaluated against threshold criteria."

    def _write_markdown(self, report: BenchmarkReport) -> Path:
        md_path = self._output_dir / f"benchmark_{report.session_id}.md"

        def fmt(v):
            if v is None:
                return "N/A"
            if isinstance(v, float):
                return f"{v:.4f}"
            return str(v)

        lines = [
            f"# Benchmark Report — {report.session_id}",
            f"**Generated:** {report.timestamp}",
            "",
            "## Executive Summary",
            report.narrative,
            "",
            f"**Overall result:** {'✅ PASS' if report.overall_pass else '❌ FAIL'}",
            "",
            "## Metric Comparison",
            "| Metric | Baseline | Improved | Delta | Direction |",
            "|--------|---------|---------|-------|-----------|",
        ]

        for key, label in [("fvd", "FVD"), ("clip_score", "CLIP-score"), ("psnr_db", "PSNR (dB)"), ("ssim", "SSIM")]:
            b = report.baseline_metrics.get(key)
            i = report.improved_metrics.get(key)
            d = report.delta.get(key, {})
            abs_d = d.get("absolute")
            improved_flag = d.get("improved", False)
            direction = "↑ Better" if improved_flag else ("↓ Worse" if abs_d is not None and abs_d != 0 else "—")
            lines.append(f"| {label} | {fmt(b)} | {fmt(i)} | {fmt(abs_d)} | {direction} |")

        lines += [
            "",
            "## Quality Gates",
            "| Gate | Result | Details |",
            "|------|--------|---------|",
        ]
        for g in report.gate_results:
            status = "✅ PASS" if g.passed else "❌ FAIL"
            lines.append(f"| {g.gate_name} | {status} | {g.description} |")

        if report.proposals_applied:
            lines += ["", "## Proposals Applied", ""]
            for p in report.proposals_applied:
                lines.append(f"- {p}")

        md_path.write_text("\n".join(lines), encoding="utf-8")
        return md_path