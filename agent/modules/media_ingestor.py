"""
Media ingestor: validate and preprocess input media before generation.
Supports text prompts, video files, and image frames as input.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
import logging
_logger = logging.getLogger(__name__)
from typing import Optional

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".gif", ".ts", ".flv"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
MAX_PROMPT_TOKENS = 512
MAX_PROMPT_CHARS = 2048  # fallback when tiktoken unavailable
MIN_FRAMES = 8
MAX_INPUT_RESOLUTION = 4096


@dataclass
class VideoMetadata:
    path: str
    duration_s: float
    width: int
    height: int
    fps: float
    codec: str
    audio_codec: Optional[str]
    frame_count: int
    file_size_bytes: int


@dataclass
class MediaInput:
    prompt: str
    prompt_tokens: int
    input_video_path: Optional[str] = None
    input_image_paths: list = field(default_factory=list)
    video_metadata: Optional[VideoMetadata] = None
    reference_frames: list = field(default_factory=list)  # PIL Images or paths
    generation_params: dict = field(default_factory=dict)
    ingest_warnings: list = field(default_factory=list)


class MediaIngestor:
    def __init__(self):
        if TIKTOKEN_AVAILABLE:
            try:
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
            except Exception:
                self._tokenizer = None
        else:
            self._tokenizer = None

    def ingest(
        self,
        prompt: str,
        video_path: Optional[str] = None,
        image_paths: Optional[list] = None,
        generation_params: Optional[dict] = None,
    ) -> MediaInput:
        warnings = []

        prompt = self._validate_prompt(prompt, warnings)
        token_count = self._count_tokens(prompt)

        video_meta = None
        frames = []
        if video_path:
            video_meta = self._probe_video(video_path, warnings)
            if video_meta and PIL_AVAILABLE:
                frames = self._extract_sample_frames(video_path, n=8)

        image_list = []
        if image_paths:
            image_list = [p for p in image_paths if Path(p).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
            skipped = len(image_paths) - len(image_list)
            if skipped:
                warnings.append(f"Skipped {skipped} unsupported image format(s)")

        return MediaInput(
            prompt=prompt,
            prompt_tokens=token_count,
            input_video_path=video_path,
            input_image_paths=image_list,
            video_metadata=video_meta,
            reference_frames=frames,
            generation_params=generation_params or {},
            ingest_warnings=warnings,
        )

    def _validate_prompt(self, prompt: str, warnings: list) -> str:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")

        tokens = self._count_tokens(prompt)
        if tokens > MAX_PROMPT_TOKENS:
            warnings.append(f"Prompt truncated from {tokens} to {MAX_PROMPT_TOKENS} tokens")
            if self._tokenizer:
                token_ids = self._tokenizer.encode(prompt)[:MAX_PROMPT_TOKENS]
                prompt = self._tokenizer.decode(token_ids)
            else:
                prompt = prompt[:MAX_PROMPT_CHARS]

        return prompt

    def _count_tokens(self, text: str) -> int:
        if self._tokenizer:
            return len(self._tokenizer.encode(text))
        return len(text) // 4  # rough estimate: 4 chars ≈ 1 token

    def _probe_video(self, path: str, warnings: list) -> Optional[VideoMetadata]:
        p = Path(path)
        if not p.exists():
            warnings.append(f"Video file not found: {path}")
            return None
        if p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            warnings.append(f"Unsupported video format: {p.suffix}")

        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
            str(path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            data = json.loads(result.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
            warnings.append("ffprobe unavailable; skipping video metadata extraction")
            return None

        video_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
        audio_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

        if not video_stream:
            warnings.append("No video stream found in input file")
            return None

        fps_raw = video_stream.get("r_frame_rate", "25/1")
        try:
            num, den = fps_raw.split("/")
            fps = float(num) / float(den)
        except (ValueError, ZeroDivisionError):
            fps = 25.0

        duration = float(data.get("format", {}).get("duration", 0.0))
        nb_frames = video_stream.get("nb_frames")
        frame_count = int(nb_frames) if nb_frames and nb_frames != "N/A" else int(fps * duration)

        if frame_count < MIN_FRAMES:
            warnings.append(f"Input video has only {frame_count} frames (minimum {MIN_FRAMES})")

        width = int(video_stream.get("width", 0))
        height = int(video_stream.get("height", 0))
        if max(width, height) > MAX_INPUT_RESOLUTION:
            warnings.append(f"Input resolution {width}×{height} exceeds maximum {MAX_INPUT_RESOLUTION}px")

        return VideoMetadata(
            path=str(path),
            duration_s=duration,
            width=width,
            height=height,
            fps=fps,
            codec=video_stream.get("codec_name", "unknown"),
            audio_codec=audio_stream.get("codec_name") if audio_stream else None,
            frame_count=frame_count,
            file_size_bytes=int(data.get("format", {}).get("size", 0)),
        )

    def _extract_sample_frames(self, video_path: str, n: int = 8) -> list:
        if not PIL_AVAILABLE:
            return []
        frames = []
        cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"select='not(mod(n,{max(1, 30 // n)}))'",
            "-vsync", "0",
            "-frames:v", str(n),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            # Parse raw RGB frames — best-effort, may fail silently
            raw = result.stdout
            if len(raw) >= 3:
                frames = [raw]  # Return raw bytes; caller handles parsing
        except (subprocess.TimeoutExpired, FileNotFoundError):
            _logger.warning("ffmpeg frame extraction unavailable; returning empty frame list.")
        return frames

    def validate_output_path(self, path: str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p