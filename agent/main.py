"""
Entry point for Pixelle-Video Enhanced Agent.
Provides CLI (via Click) and FastAPI REST server.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import click

# ── FastAPI schemas ──────────────────────────────────────────────────────────

def _make_app(orchestrator):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import PlainTextResponse
        from pydantic import BaseModel, Field
    except ImportError:
        click.echo("FastAPI not installed. Run: pip install fastapi uvicorn", err=True)
        sys.exit(1)

    app = FastAPI(
        title="Pixelle-Video Enhanced Agent",
        description="AI video generation with SOTA models, quality evaluation, and self-improving research",
        version="1.0.0",
    )

    class GenerateRequest(BaseModel):
        prompt: str = Field(..., min_length=1, max_length=2048)
        output_path: Optional[str] = None
        reference_video_path: Optional[str] = None
        reference_image_path: Optional[str] = None
        num_frames: int = Field(49, ge=8, le=300)
        num_inference_steps: int = Field(50, ge=10, le=200)
        guidance_scale: float = Field(6.0, ge=1.0, le=20.0)
        backend: str = Field("auto", pattern="^(auto|cogvideox|animatediff|wan21)$")
        fps: int = Field(8, ge=1, le=60)
        seed: Optional[int] = None
        apply_improvements: bool = False

    class ProposalRequest(BaseModel):
        fvd: Optional[float] = None
        clip_score: Optional[float] = None
        psnr_db: Optional[float] = None
        ssim: Optional[float] = None
        issues: list = Field(default_factory=list)

    class BenchmarkRequest(BaseModel):
        baseline_video_path: str
        improved_video_path: str
        prompt: str
        proposals_applied: list = Field(default_factory=list)

    @app.get("/health")
    def health():
        return {"status": "ok", "agent": "pixelle-video-enhanced", "version": "1.0.0"}

    @app.post("/generate")
    async def generate(request: GenerateRequest):
        params = {
            "num_frames": request.num_frames,
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "fps": request.fps,
            "backend": request.backend,
        }
        if request.seed is not None:
            params["seed"] = request.seed
        result = await orchestrator.generate(
            prompt=request.prompt,
            output_path=request.output_path,
            reference_video_path=request.reference_video_path,
            reference_image_path=request.reference_image_path,
            generation_params=params,
            apply_improvements=request.apply_improvements,
        )
        return result

    @app.post("/proposals")
    async def get_proposals(request: ProposalRequest):
        result = await orchestrator.get_proposals(
            quality_metrics={
                "fvd": request.fvd,
                "clip_score": request.clip_score,
                "psnr_db": request.psnr_db,
                "ssim": request.ssim,
                "issues": request.issues,
            }
        )
        return result

    @app.post("/benchmark")
    async def run_benchmark(request: BenchmarkRequest):
        result = await orchestrator.benchmark(
            baseline_video_path=request.baseline_video_path,
            improved_video_path=request.improved_video_path,
            prompt=request.prompt,
            proposals_applied=request.proposals_applied,
        )
        return result

    @app.post("/knowledge/update")
    async def update_knowledge():
        result = await orchestrator.update_knowledge()
        return result

    @app.get("/cost")
    def get_cost():
        return orchestrator.get_cost_report()

    @app.get("/sessions")
    def get_sessions(limit: int = 20):
        return orchestrator._get_memory().get_recent_sessions(limit=limit)

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics():
        return orchestrator.get_prometheus_metrics()

    return app


# ── CLI ──────────────────────────────────────────────────────────────────────

@click.group()
@click.option("--config", "config_path", default="config/agent_config.yaml", help="Config file path")
@click.pass_context
def cli(ctx, config_path):
    ctx.ensure_object(dict)
    config = {}
    try:
        import yaml
        cfg_path = Path(config_path)
        if cfg_path.exists():
            config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except ImportError:
        click.echo("Warning: PyYAML not installed; config file ignored.", err=True)
    ctx.obj["config"] = config


@cli.command()
@click.argument("prompt")
@click.option("--output", "-o", default=None, help="Output video path")
@click.option("--reference", "-r", default=None, help="Reference video for quality comparison")
@click.option("--image", "-i", default=None, help="Reference image for I2V")
@click.option("--frames", default=49, help="Number of frames to generate")
@click.option("--steps", default=50, help="Inference steps")
@click.option("--guidance", default=6.0, type=float, help="Guidance scale")
@click.option("--backend", default="auto", type=click.Choice(["auto", "cogvideox", "animatediff", "wan21"]))
@click.option("--fps", default=8, help="Output FPS")
@click.option("--seed", default=None, type=int, help="Random seed")
@click.option("--apply-improvements", is_flag=True, help="Auto-retry with improvements on gate failure")
@click.pass_context
def generate(ctx, prompt, output, reference, image, frames, steps, guidance, backend, fps, seed, apply_improvements):
    """Generate a video from a text prompt."""
    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    params = {
        "num_frames": frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "fps": fps,
        "backend": backend,
    }
    if seed is not None:
        params["seed"] = seed

    result = asyncio.run(
        orch.generate(
            prompt=prompt,
            output_path=output,
            reference_video_path=reference,
            reference_image_path=image,
            generation_params=params,
            apply_improvements=apply_improvements,
        )
    )
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.option("--fvd", default=None, type=float, help="Current FVD score")
@click.option("--clip", default=None, type=float, help="Current CLIP-score")
@click.option("--psnr", default=None, type=float, help="Current PSNR (dB)")
@click.option("--issues", default="", help="Comma-separated quality issues")
@click.pass_context
def proposals(ctx, fvd, clip, psnr, issues):
    """Get improvement proposals for given quality metrics."""
    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    issues_list = [i.strip() for i in issues.split(",") if i.strip()]
    result = asyncio.run(
        orch.get_proposals({
            "fvd": fvd,
            "clip_score": clip,
            "psnr_db": psnr,
            "issues": issues_list,
        })
    )
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.argument("baseline_video")
@click.argument("improved_video")
@click.argument("prompt")
@click.option("--proposals-applied", default="", help="Comma-separated proposals applied")
@click.pass_context
def benchmark(ctx, baseline_video, improved_video, prompt, proposals_applied):
    """Compare baseline vs improved video quality metrics."""
    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    pa = [p.strip() for p in proposals_applied.split(",") if p.strip()]
    result = asyncio.run(
        orch.benchmark(
            baseline_video_path=baseline_video,
            improved_video_path=improved_video,
            prompt=prompt,
            proposals_applied=pa,
        )
    )
    click.echo(json.dumps(result, indent=2))


@cli.command("update-knowledge")
@click.pass_context
def update_knowledge(ctx):
    """Trigger a manual knowledge base update from ArXiv and Semantic Scholar."""
    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    result = asyncio.run(orch.update_knowledge())
    click.echo(json.dumps(result, indent=2))


@cli.command("cost-report")
@click.option("--days", default=30, help="Number of days to include")
@click.pass_context
def cost_report(ctx, days):
    """Show LLM API cost summary."""
    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    result = orch.get_cost_report()
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.option("--host", default="0.0.0.0", help="Bind host")
@click.option("--port", default=7802, help="Bind port")
@click.option("--start-scheduler", "start_sched", is_flag=True, help="Start daily knowledge update scheduler")
@click.pass_context
def serve(ctx, host, port, start_sched):
    """Start the FastAPI REST server."""
    try:
        import uvicorn
    except ImportError:
        click.echo("uvicorn not installed. Run: pip install uvicorn", err=True)
        sys.exit(1)

    from agent.orchestrator import PixelleOrchestrator
    orch = PixelleOrchestrator(config=ctx.obj["config"])
    if start_sched:
        orch.start_scheduler()
    app = _make_app(orch)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    cli()
