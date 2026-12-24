"""Murivo-TTS: compact 48 kHz text-to-speech."""

__version__ = "1.0.0"
__all__ = ["MurivoTTS", "RELEASES"]


def __getattr__(name):
    # Imported on first use, so `import murivo.text` works without PyTorch.
    if name in __all__:
        from . import inference
        return getattr(inference, name)
    raise AttributeError(name)
