"""
Core agent decision loop for Pixelle-Video Enhanced.
Orchestrates the full pipeline: ingest → generate → analyze → propose → benchmark.
"""

from __future__ import annotations
import traceback
import warnings

import asyncio
import time
import uuid
from pathlib import Path
from typing import Optional, List

MAX_IMPROVEMENT_RETRIES = 3


class PixelleOrchestrator:
    def __init__(self, config: Optional[dict] = None):
        self._config = config or {}
        self._memory = None
        self._llm = None
        self._hf = None
        self._ingestor = None
        self._generator = None
        self._quality = None
        self._proposer = None
        self._benchmark = None
        self._scheduler = None
        self._prometheus_counters = {
            "generations_total": 0,
            "generations_failed": 0,
            "quality_gate_failures": 0,
            "proposals_generated": 0,
            "benchmarks_run": 0,
            "knowledge_updates": 0,
        }

    # ── Lazy initialization ──────────────────────────────────────────────────

    def _get_memory(self):
        if self._memory is None:
            from agent.memory.memory_manager import MemoryManager
            db_path = self._config.get("memory", {}).get("db_path", "data/pixelle_agent.db")
            self._memory = MemoryManager(db_path=db_path)
        return self._memory

    def _get_llm(self):
        if self._llm is None:
            from tools.llm_client import UnifiedLLMClient
            self._llm = UnifiedLLMClient(memory_manager=self._get_memory())
        return self._llm

    def _get_hf(self):
        if self._hf is None:
            from tools.hf_model_manager import HFModelManager
            self._hf = HFModelManager(config=self._config.get("hf_models", {}))
        return self._hf

    def _get_ingestor(self):
        if self._ingestor is None:
            from agent.modules.media_ingestor import MediaIngestor
            self._ingestor = MediaIngestor()
        return self._ingestor

    def _get_generator(self):
        if self._generator is None:
            from agent.modules.video_generator import VideoGenerator
            self._generator = VideoGenerator(
                hf_model_manager=self._get_hf(),
                config=self._config.get("video_generation", {}),
            )
        return self._generator

    def _get_quality(self):
        if self._quality is None:
            from agent.modules.quality_analyzer import QualityAnalyzer
            self._quality = QualityAnalyzer(hf_model_manager=self._get_hf())
        return self._quality

    def _get_proposer(self):
        if self._proposer is None:
            from agent.modules.improvement_proposer import ImprovementProposer
            self._proposer = ImprovementProposer(
                hf_model_manager=self._get_hf(),
                llm_client=self._get_llm(),
                memory_manager=self._get_memory(),
            )
        return self._proposer

    def _get_benchmark(self):
        if self._benchmark is None:
            from agent.modules.benchmark_runner import BenchmarkRunner
            out_dir = self._config.get("benchmark", {}).get("output_dir", "data/benchmarks")
            self._benchmark = BenchmarkRunner(
                llm_client=self._get_llm(),
                output_dir=out_dir,
            )
        return self._benchmark

    # ── Main pipeline ────────────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        output_path: Optional[str] = None,
        reference_video_path: Optional[str] = None,
        reference_image_path: Optional[str] = None,
        generation_params: Optional[dict] = None,
        apply_improvements: bool = False,
    ) -> dict:
        session_id = str(uuid.uuid4())[:12]
        generation_params = generation_params or {}

        if output_path is None:
            out_dir = Path(self._config.get("output_dir", "data/outputs"))
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(out_dir / f"{session_id}.mp4")

        # Step 1: Ingest
        media_input = self._get_ingestor().ingest(
            prompt=prompt,
            video_path=reference_video_path,
            generation_params=generation_params,
        )

        # Step 2: Generate (with retry on quality gate failure)
        gen_result = None
        quality_report = None
        proposals = []
        retry_count = 0
        current_params = {**generation_params}

        while retry_count <= MAX_IMPROVEMENT_RETRIES:
            gen_result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda p=current_params: self._get_generator().generate(
                    prompt=media_input.prompt,
                    output_path=output_path,
                    reference_image_path=reference_image_path,
                    **p,
                ),
            )
            self._prometheus_counters["generations_total"] += 1

            if not gen_result.success:
                self._prometheus_counters["generations_failed"] += 1
                break

            # Step 3: Quality evaluation
            quality_report = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._get_quality().analyze(
                    generated_video_path=output_path,
                    reference_video_path=reference_video_path,
                    prompt=media_input.prompt,
                ),
            )

            if quality_report.passes_gate() or not apply_improvements:
                break

            # Step 4: Quality gate failed — get improvement proposals
            self._prometheus_counters["quality_gate_failures"] += 1
            if retry_count < MAX_IMPROVEMENT_RETRIES:
                proposals = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._get_proposer().propose(
                        quality_report_dict=quality_report.to_dict(),
                    ),
                )
                self._prometheus_counters["proposals_generated"] += len(proposals)

                # Attempt to apply first proposal's implementation hint as param patch
                if proposals:
                    patched = self._try_apply_proposal_params(
                        proposals[0].implementation_hint, current_params
                    )
                    if patched:
                        current_params = patched

            retry_count += 1

        # Step 5: Persist session
        if gen_result:
            qr_dict = quality_report.to_dict() if quality_report else {}
            self._get_memory().save_generation_session(
                session_id=session_id,
                prompt=media_input.prompt,
                backend_used=gen_result.backend_used,
                output_path=output_path,
                generation_result={
                    "num_frames": gen_result.num_frames,
                    "fps": gen_result.fps,
                    "latency_ms": gen_result.latency_ms,
                    "generation_params": gen_result.generation_params,
                },
                quality_report=qr_dict,
            )

            if proposals:
                self._get_memory().save_proposals(
                    session_id=session_id,
                    proposals=[p.to_dict() for p in proposals],
                )

        return {
            "session_id": session_id,
            "output_path": output_path,
            "backend_used": gen_result.backend_used if gen_result else None,
            "success": gen_result.success if gen_result else False,
            "quality_report": quality_report.to_dict() if quality_report else None,
            "proposals": [p.to_dict() for p in proposals],
            "retries": retry_count,
            "warnings": media_input.ingest_warnings + (gen_result.warnings if gen_result else []),
        }

    async def get_proposals(self, quality_metrics: dict) -> dict:
        proposals = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._get_proposer().propose(quality_report_dict=quality_metrics),
        )
        self._prometheus_counters["proposals_generated"] += len(proposals)
        return {"proposals": [p.to_dict() for p in proposals]}

    async def benchmark(
        self,
        baseline_video_path: str,
        improved_video_path: str,
        prompt: str,
        proposals_applied: Optional[List[str]] = None,
    ) -> dict:
        # Analyze both videos
        baseline_report, improved_report = await asyncio.gather(
            asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._get_quality().analyze(baseline_video_path, prompt=prompt),
            ),
            asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._get_quality().analyze(improved_video_path, prompt=prompt),
            ),
        )

        report = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._get_benchmark().compare(
                baseline=baseline_report.to_dict(),
                improved=improved_report.to_dict(),
                proposals_applied=proposals_applied,
            ),
        )
        self._prometheus_counters["benchmarks_run"] += 1

        # Persist
        self._get_memory().save_benchmark(
            session_id=report.session_id,
            baseline_metrics=report.baseline_metrics,
            improved_metrics=report.improved_metrics,
            delta=report.delta,
            overall_pass=report.overall_pass,
            narrative=report.narrative,
            proposals_applied=report.proposals_applied,
            markdown_path=report.markdown_path or "",
        )

        return report.to_dict()

    async def update_knowledge(self) -> dict:
        from tools.knowledge_updater import KnowledgeUpdater
        updater = KnowledgeUpdater(memory_manager=self._get_memory())
        result = await asyncio.get_event_loop().run_in_executor(
            None, updater.run_update,
        )
        self._prometheus_counters["knowledge_updates"] += 1
        return result

    def get_cost_report(self) -> dict:
        return self._get_memory().get_cost_summary(days=30)

    def get_prometheus_metrics(self) -> str:
        lines = []
        for name, value in self._prometheus_counters.items():
            lines.append(f"# HELP pixelle_{name} Pixelle-Video Enhanced counter: {name}")
            lines.append(f"# TYPE pixelle_{name} counter")
            lines.append(f"pixelle_{name} {value}")
        stats = self._get_memory().get_stats()
        for key, val in stats.items():
            safe_key = key.replace(" ", "_")
            lines.append(f"pixelle_memory_{safe_key} {val}")
        return "\n".join(lines) + "\n"

    def start_scheduler(self):
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger

            self._scheduler = BackgroundScheduler()
            self._scheduler.add_job(
                self._daily_knowledge_loop,
                trigger=CronTrigger(hour=6, minute=0),
                id="daily_knowledge_update",
                replace_existing=True,
            )
            self._scheduler.start()
        except ImportError:
            import warnings
            warnings.warn("APScheduler not installed; daily knowledge scheduler disabled.")

    def _daily_knowledge_loop(self):
        try:
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(self.update_knowledge())
            loop.close()
        except Exception:
            import warnings
            warnings.warn(f"Daily knowledge loop failed: {traceback.format_exc()}")

    def _try_apply_proposal_params(self, hint: str, current_params: dict) -> Optional[dict]:
        if not hint:
            return None
        patched = {**current_params}
        hint_lower = hint.lower()
        if "steps=100" in hint_lower or "num_inference_steps=100" in hint_lower:
            patched["num_inference_steps"] = 100
            return patched
        if "guidance_scale=7" in hint_lower or "guidance=7" in hint_lower:
            patched["guidance_scale"] = 7.5
            return patched
        if "cogvideox-5b" in hint_lower:
            patched["backend"] = "cogvideox"
            return patched
        return None
