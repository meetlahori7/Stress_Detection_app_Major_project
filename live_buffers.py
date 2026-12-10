"""Memory-bounded buffers for live camera and microphone input."""
from __future__ import annotations

import threading
import zlib
from collections import deque
from typing import Optional, Tuple

import numpy as np

from decision import sample_positions


class LiveState:
    def __init__(
        self,
        max_frames: int = 60,
        audio_window_s: float = 3.0,
    ) -> None:
        self.lock = threading.Lock()
        self.frames: deque = deque(maxlen=max_frames)
        self.audio: deque = deque()
        self.audio_sample_count = 0
        self.audio_window_s = audio_window_s
        self.sample_rate: Optional[int] = None
        self.face = None
        self.voice = None

    def add_frame(self, frame_bgr: np.ndarray) -> None:
        if not frame_bgr.flags.c_contiguous:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        compressed = zlib.compress(memoryview(frame_bgr), level=1)
        use_compressed = len(compressed) < frame_bgr.nbytes
        payload = compressed if use_compressed else frame_bgr.tobytes()
        with self.lock:
            self.frames.append((frame_bgr.shape, payload, use_compressed))

    def add_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self.lock:
            self.sample_rate = sample_rate
            if not samples.size:
                return

            max_samples = max(1, int(self.audio_window_s * sample_rate))
            if samples.size > max_samples:
                samples = samples[-max_samples:].copy()
            self.audio.append(samples)
            self.audio_sample_count += samples.size

            excess = self.audio_sample_count - max_samples
            while excess > 0:
                oldest = self.audio[0]
                if oldest.size <= excess:
                    self.audio.popleft()
                    self.audio_sample_count -= oldest.size
                    excess -= oldest.size
                else:
                    self.audio[0] = oldest[excess:].copy()
                    self.audio_sample_count -= excess
                    excess = 0

    def snapshot(
        self,
        frame_count: int = 5,
    ) -> Tuple[list, Optional[np.ndarray], Optional[int]]:
        with self.lock:
            encoded_frames = list(self.frames)
            chunks = list(self.audio)
            sample_rate = self.sample_rate

        positions = sample_positions(len(encoded_frames), frame_count)
        frames = []
        for position in positions:
            shape, payload, compressed = encoded_frames[position]
            pixels = zlib.decompress(payload) if compressed else payload
            frame = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
            frames.append(frame)

        audio = None
        if chunks and sample_rate:
            audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return frames, audio, sample_rate

    def reset(self) -> None:
        with self.lock:
            self.frames.clear()
            self.audio.clear()
            self.audio_sample_count = 0
            self.sample_rate = None
        self.face = None
        self.voice = None
