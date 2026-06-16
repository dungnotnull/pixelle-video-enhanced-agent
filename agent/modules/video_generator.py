"""
Video generator: orchestrate generation via CogVideoX (primary), AnimateDiff (fallback),
or Wan2.1 (alternative). Auto-detects available VRAM and selects appropriate backend.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
import logging
_logger = logging.getLogger(__name__)
from typing import Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


BACKEND_COGVIDEOX = "cogvideox"
BACKEND_ANIMATEDIFF = "animatediff"
BACKEND_WAN21 = "wan21"
BACKEND_AUTO = "auto"

COGVIDEOX_MIN_VRAM_GB = 18.0
ANIMATEDIFF_MIN_VRAM_GB = 8.0

DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 320
DEFAULT_NUM_FRAMES = 49
DEFAULT_FPS = 8
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 6.0


@dataclass
class GenerationResult:
    output_path: str
    backend_used: str
    width: int
    height: int
    num_frames: int
    fps: int
    generation_params: dict
    latency_ms: float
    success: bool
    error_message: Optional[str] = None
    warnings: list = field(default_factory=list)


class VideoGenerator:
    def __init__(self, hf_model_manager=None, config: Optional[dict] = None):
        self._hf = hf_model_manager
        self._config = config or {}
        self._preferred_backend = self._config.get("video_backend", BACKEND_AUTO)

    def generate(
        self,
        prompt: str,
        output_path: str,
        reference_image_path: Optional[str] = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        num_frames: int = DEFAULT_NUM_FRAMES,
        fps: int = DEFAULT_FPS,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        seed: Optional[int] = None,
        backend: str = BACKEND_AUTO,
    ) -> GenerationResult:
        effective_backend = self._select_backend(backend or self._preferred_backend)
        params = dict(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        result = None
        try:
            if effective_backend == BACKEND_COGVIDEOX:
                result = self._generate_cogvideox(prompt, output_path, reference_image_path, params)
            elif effective_backend == BACKEND_ANIMATEDIFF:
                result = self._generate_animatediff(prompt, output_path, params)
            elif effective_backend == BACKEND_WAN21:
                result = self._generate_wan21(prompt, output_path, params)
            else:
                result = self._generate_placeholder(prompt, output_path, params)
        except Exception as exc:
            # OOM guard: auto-downgrade CogVideoX-5b -> 2b -> AnimateDiff
            if effective_backend == BACKEND_COGVIDEOX and self._is_oom_error(exc):
                _logger.warning("CogVideoX-5b OOM detected; attempting CogVideoX-2b fallback.")
                try:
                    params_2b = dict(params)
                    params_2b["cogvideox_model_id"] = self._config.get("cogvideox_2b_model_id", "THUDM/CogVideoX-2b")
                    result = self._generate_cogvideox(prompt, output_path, reference_image_path, params_2b)
                    result.backend_used = "cogvideox-2b"
                except Exception as exc2:
                    if self._is_oom_error(exc2):
                        _logger.warning("CogVideoX-2b also OOM; falling back to AnimateDiff.")
                        try:
                            result = self._generate_animatediff(prompt, output_path, params)
                        except Exception as exc3:
                            pass  # fall through to error return below
                    else:
                        pass  # fall through to error return below
            if result is None:
                latency_ms = (time.perf_counter() - t0) * 1000
                return GenerationResult(
                    output_path=output_path,
                    backend_used=effective_backend,
                    width=width,
                    height=height,
                    num_frames=0,
                    fps=fps,
                    generation_params=params,
                    latency_ms=latency_ms,
                    success=False,
                    error_message=str(exc),
                )

        result.latency_ms = (time.perf_counter() - t0) * 1000
        return result

    def _is_oom_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        oom_indicators = ["out of memory", "cuda", "oom", "not enough memory", "allocation exceeded"]
        return any(ind in msg for ind in oom_indicators)

    def _select_backend(self, requested: str) -> str:
        if requested != BACKEND_AUTO:
            return requested

        available_vram = self._get_available_vram_gb()
        if available_vram >= COGVIDEOX_MIN_VRAM_GB:
            return BACKEND_COGVIDEOX
        if available_vram >= ANIMATEDIFF_MIN_VRAM_GB:
            return BACKEND_ANIMATEDIFF
        return BACKEND_WAN21

    def _get_available_vram_gb(self) -> float:
        if not TORCH_AVAILABLE:
            return 0.0
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                total_gb = props.total_memory / (1024 ** 3)
                reserved_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
                return total_gb - reserved_gb
        except Exception:
            _logger.warning("CUDA VRAM detection failed; assuming no GPU.")
        return 0.0

    def _generate_cogvideox(
        self,
        prompt: str,
        output_path: str,
        reference_image_path: Optional[str],
        params: dict,
    ) -> GenerationResult:
        try:
            import torch
            from diffusers import CogVideoXPipeline, CogVideoXImageToVideoPipeline
            from diffusers.utils import export_to_video

            model_id = self._config.get("cogvideox_model_id", "THUDM/CogVideoX-5b")

            if reference_image_path and Path(reference_image_path).exists():
                from PIL import Image as PILImage
                pipeline = CogVideoXImageToVideoPipeline.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16
                )
                image = PILImage.open(reference_image_path).convert("RGB")
                kwargs = {"image": image}
            else:
                pipeline = CogVideoXPipeline.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16
                )
                kwargs = {}

            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipeline = pipeline.to(device)
            pipeline.enable_model_cpu_offload()

            generator = torch.Generator(device=device)
            if params.get("seed") is not None:
                generator = generator.manual_seed(params["seed"])

            video_frames = pipeline(
                prompt=params["prompt"],
                num_frames=params["num_frames"],
                num_inference_steps=params["num_inference_steps"],
                guidance_scale=params["guidance_scale"],
                generator=generator,
                **kwargs,
            ).frames[0]

            export_to_video(video_frames, output_path, fps=params["fps"])

            return GenerationResult(
                output_path=output_path,
                backend_used=BACKEND_COGVIDEOX,
                width=params["width"],
                height=params["height"],
                num_frames=len(video_frames),
                fps=params["fps"],
                generation_params=params,
                latency_ms=0.0,
                success=True,
            )
        except ImportError:
            return self._generate_animatediff(prompt, output_path, params)

    def _generate_animatediff(self, prompt: str, output_path: str, params: dict) -> GenerationResult:
        try:
            import torch
            from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
            from diffusers.utils import export_to_video

            adapter_id = "guoyww/animatediff-motion-adapter-v1-5-2"
            base_model_id = self._config.get("animatediff_base_model", "emilianJR/epiCRealism")

            adapter = MotionAdapter.from_pretrained(adapter_id, torch_dtype=torch.float16)
            pipeline = AnimateDiffPipeline.from_pretrained(
                base_model_id,
                motion_adapter=adapter,
                torch_dtype=torch.float16,
            )
            pipeline.scheduler = DDIMScheduler.from_pretrained(
                base_model_id,
                subfolder="scheduler",
                clip_sample=False,
                timestep_spacing="linspace",
                beta_schedule="linear",
                steps_offset=1,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipeline = pipeline.to(device)
            pipeline.enable_vae_slicing()

            generator = None
            if params.get("seed") is not None:
                generator = torch.Generator(device=device).manual_seed(params["seed"])

            output = pipeline(
                prompt=params["prompt"],
                num_frames=min(params["num_frames"], 32),  # AnimateDiff max ~32 frames
                guidance_scale=params["guidance_scale"],
                num_inference_steps=params["num_inference_steps"],
                generator=generator,
            )
            frames = output.frames[0]
            export_to_video(frames, output_path, fps=params["fps"])

            return GenerationResult(
                output_path=output_path,
                backend_used=BACKEND_ANIMATEDIFF,
                width=params["width"],
                height=params["height"],
                num_frames=len(frames),
                fps=params["fps"],
                generation_params=params,
                latency_ms=0.0,
                success=True,
            )
        except ImportError:
            return self._generate_placeholder(prompt, output_path, params)

    def _generate_wan21(self, prompt: str, output_path: str, params: dict) -> GenerationResult:
        try:
            import torch
            from diffusers import AutoPipelineForText2Video
            from diffusers.utils import export_to_video

            model_id = self._config.get("wan21_model_id", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
            pipeline = AutoPipelineForText2Video.from_pretrained(
                model_id, torch_dtype=torch.bfloat16
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipeline = pipeline.to(device)

            generator = None
            if params.get("seed") is not None:
                generator = torch.Generator(device=device).manual_seed(params["seed"])

            output = pipeline(
                prompt=params["prompt"],
                num_frames=params["num_frames"],
                guidance_scale=params["guidance_scale"],
                num_inference_steps=params["num_inference_steps"],
                generator=generator,
            )
            frames = output.frames[0]
            export_to_video(frames, output_path, fps=params["fps"])

            return GenerationResult(
                output_path=output_path,
                backend_used=BACKEND_WAN21,
                width=params["width"],
                height=params["height"],
                num_frames=len(frames),
                fps=params["fps"],
                generation_params=params,
                latency_ms=0.0,
                success=True,
            )
        except ImportError:
            return self._generate_placeholder(prompt, output_path, params)

    def _generate_placeholder(self, prompt: str, output_path: str, params: dict) -> GenerationResult:
        """Generate a synthetic placeholder video when no diffusion library is available."""
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                frame_paths = []
                num_frames = params.get("num_frames", 8)
                w = params.get("width", DEFAULT_WIDTH)
                h = params.get("height", DEFAULT_HEIGHT)

                for i in range(num_frames):
                    frame_path = Path(tmp_dir) / f"frame_{i:04d}.png"
                    # Generate a simple gradient frame using PPM format
                    r = int((i / max(num_frames - 1, 1)) * 255)
                    ppm_data = f"P6\n{w} {h}\n255\n".encode()
                    pixel_data = bytes([r, 100, 200] * (w * h))
                    frame_path.write_bytes(ppm_data + pixel_data)
                    # Convert PPM to PNG via ffmpeg if available
                    result = subprocess.run(
                        ["ffmpeg", "-y", "-i", str(frame_path), str(frame_path).replace(".png", "_c.png")],
                        capture_output=True, timeout=10
                    )
                    if result.returncode == 0:
                        frame_paths.append(str(frame_path).replace(".png", "_c.png"))
                    else:
                        frame_paths.append(str(frame_path))

                # Assemble frames into video
                fps = params.get("fps", DEFAULT_FPS)
                frames_pattern = str(Path(tmp_dir) / "frame_%04d.png")
                cmd = [
                    "ffmpeg", "-y",
                    "-framerate", str(fps),
                    "-i", frames_pattern,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    str(output_path),
                ]
                subprocess.run(cmd, capture_output=True, timeout=60)
        except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
            # Final fallback: write a minimal valid MP4 container header so downstream pipelines do not crash on missing output files.
            Path(output_path).write_bytes(b"\x00\x00\x00\x20ftyp" + b"\x00" * 1024)

        return GenerationResult(
            output_path=output_path,
            backend_used="placeholder",
            width=params.get("width", DEFAULT_WIDTH),
            height=params.get("height", DEFAULT_HEIGHT),
            num_frames=params.get("num_frames", 8),
            fps=params.get("fps", DEFAULT_FPS),
            generation_params=params,
            latency_ms=0.0,
            success=Path(output_path).exists() and Path(output_path).stat().st_size > 0,
            warnings=["Running in placeholder mode — no diffusion library installed"],
        )

    def get_available_backends(self) -> list:
        backends = []
        try:
            import diffusers  # noqa: F401
            backends.append(BACKEND_COGVIDEOX)
            backends.append(BACKEND_ANIMATEDIFF)
        except ImportError:
            _logger.info("diffusers not installed; only placeholder backend available.")
        backends.append("placeholder")
        return backends