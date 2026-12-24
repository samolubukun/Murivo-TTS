"""Small audio helpers."""
import wave

import numpy as np


def clean_audio_boundaries(wav: np.ndarray, sr: int = 16000, fade_ms: float = 25.0, target_peak: float = 0.95) -> np.ndarray:
    """Trim to zero crossings, fade both ends and normalise the peak."""
    if len(wav) == 0:
        return wav
    fade = max(16, min(int(sr * fade_ms / 1000.0), len(wav) // 4))
    start = next((i for i in range(min(fade, len(wav) - 1)) if wav[i] * wav[i + 1] <= 0), 0)
    end = next((i for i in range(len(wav) - 1, max(len(wav) - fade, 0), -1) if wav[i] * wav[i - 1] <= 0), len(wav))
    out = wav[start:end].copy()
    if len(out) < fade * 2:
        return out
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    out[:fade] *= ramp
    out[-fade:] *= 1.0 - ramp
    peak = np.max(np.abs(out))
    return out * (target_peak / peak) if peak > 1e-4 else out


def save_wav(path, wav: np.ndarray, sr: int = 48000) -> None:
    """Write mono 16-bit PCM."""
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
