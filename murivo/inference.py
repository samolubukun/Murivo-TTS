"""Load any Murivo checkpoint (released or self-trained) and synthesize 48 kHz speech."""
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .audio import clean_audio_boundaries, save_wav
from .codec import AudioVAE, AudioVAEConfig
from .model import MurivoModel
from .text import EnglishFrontend, OctaFrontend, PanAfricanFrontend, SingleLanguageFrontend

VAE_REPO = "openbmb/VoxCPM2"


@dataclass(frozen=True)
class Release:
    repo: str
    filename: str
    frontend: str
    languages: Tuple[str, ...]
    steps: int = 20
    guidance: float = 1.8
    min_durations: bool = False
    clean_output: bool = False
    default_speakers: Dict[str, int] = field(default_factory=dict)


def _single(language: str) -> Release:
    return Release(f"samuelolubukun/murivo-tts-21m-{language}", f"murivo_21m_{language}.pt",
                   "english" if language == "english" else "single", (language,))


_EIGHT = ("swahili", "hausa", "yoruba", "igbo", "luganda", "fulfulde", "luo", "twi")
# Octa speaker slot that best matches each language, measured by flow loss on real recordings.
_OCTA_SPEAKERS = {"hausa": 1, "yoruba": 2, "igbo": 3, "swahili": 4, "twi": 6, "luganda": 7, "fulfulde": 10, "luo": 9}

RELEASES = {
    **{lang: _single(lang) for lang in ("english", "yoruba", "hausa", "igbo")},
    "octa": Release("samuelolubukun/murivo-tts-octa-21m", "murivo_tts_octa.pt", "octa", _EIGHT,
                    min_durations=True, default_speakers=_OCTA_SPEAKERS),
    "deca": Release("samuelolubukun/murivo-tts-deca-21m", "murivo_tts_deca.pt", "pan_african", _EIGHT + ("ewe", "wolof"),
                    steps=32, min_durations=True, clean_output=True),
}


def load_checkpoint(path: str) -> dict:
    # Checkpoints are plain tensors, lists and dicts, so weights_only keeps untrusted files safe.
    return torch.load(path, map_location="cpu", weights_only=True)


def build_model(ck: dict, language: str = "english") -> MurivoModel:
    """Build the model for a checkpoint, converting the older single-language layout."""
    state = dict(ck.get("ema") or ck["model"])
    if "spk.weight" in state:
        legacy = state.pop("spk.weight")
        state.setdefault("spk_emb.weight", legacy)
    lang_order = list(ck.get("lang_order") or [language])
    n_spk = state["spk_emb.weight"].shape[0]
    spk_order = list(ck.get("spk_order") or [])[:n_spk]
    spk_order += [f"spk_{i}" for i in range(len(spk_order), n_spk)]
    model = MurivoModel(ck["cfg"], ck["vocab"], lang_order, spk_order)

    # Single-language checkpoints have no language or reference-voice weights: zeros leave them unaffected.
    target = model.state_dict()
    for key in ("lang_emb.weight", "spk_proj.weight", "spk_proj.bias"):
        if key not in state:
            state[key] = torch.zeros_like(target[key])
    for key in ("lat_mean", "lat_std"):
        if key not in state and key in ck:
            state[key] = ck[key]
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model


class MurivoTTS:
    """
    >>> tts = MurivoTTS("deca")
    >>> audio = tts.synthesize("Nanga def!", language="wolof")   # 48 kHz float32
    """

    def __init__(self, model: str = "deca", device: Optional[str] = None, vae_path: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        release = RELEASES.get(model)
        if release:
            path = hf_hub_download(release.repo, release.filename)
        elif os.path.isfile(model):
            path = model
        else:
            raise ValueError(f"'{model}' is neither a released model {list(RELEASES)} nor a checkpoint file")
        ck = load_checkpoint(path)

        frontend = release.frontend if release else ck.get("frontend")
        if frontend is None:
            raise ValueError("This checkpoint does not say which text frontend it needs; load it by release name")
        self.languages = list(release.languages if release else ck["lang_order"])
        self.model = build_model(ck, self.languages[0]).to(self.device).eval()

        self.voices = ck.get("voices", {})
        self.default_speakers = dict(release.default_speakers if release else ck.get("default_speakers", {}))
        self.default_speakers.update(ck.get("anchor_speakers", {}))
        self.default_speakers.update({lang: slots[0] for lang, slots in self.voices.items() if slots})
        self.steps = release.steps if release else 32
        self.guidance = release.guidance if release else 1.8
        self.min_durations = release.min_durations if release else ck.get("min_durations", True)
        self.clean_output = release.clean_output if release else True
        self.frontend_name = frontend
        self._frontends: dict = {}
        self._english_dict = None
        if frontend == "english":
            self._english_dict = hf_hub_download(release.repo, "cmu_ipa_dict.json")
        self.vae = self._load_vae(vae_path)

    def _load_vae(self, vae_path: Optional[str]) -> AudioVAE:
        with open(hf_hub_download(VAE_REPO, "config.json"), encoding="utf-8") as f:
            vae = AudioVAE(AudioVAEConfig(**json.load(f)["audio_vae_config"]))
        weights = torch.load(vae_path or hf_hub_download(VAE_REPO, "audiovae.pth"), map_location="cpu", weights_only=True)
        vae.load_state_dict(weights.get("state_dict", weights))
        return vae.to(self.device).eval().requires_grad_(False)

    def speaker_id(self, speaker: Union[int, str]) -> int:
        """A voice slot number, or one of the names in `self.model.spk_order`. Digits always mean the slot number."""
        if isinstance(speaker, str) and not speaker.isdigit():
            if speaker not in self.model.spk_order:
                raise ValueError(f"Unknown voice '{speaker}'; this model has {self.model.spk_order}")
            return self.model.spk_order.index(speaker)
        return int(speaker)

    def encode_text(self, text: str, language: str) -> torch.Tensor:
        vocab = self.model.vocab
        if self.frontend_name == "pan_african":
            ids = self._frontends.setdefault("all", PanAfricanFrontend(vocab)).encode(text, lang=language)
        else:
            if language not in self._frontends:
                if self.frontend_name == "english":
                    self._frontends[language] = EnglishFrontend(vocab, self._english_dict)
                else:
                    cls = OctaFrontend if self.frontend_name == "octa" else SingleLanguageFrontend
                    self._frontends[language] = cls(vocab, language)
            ids = self._frontends[language].encode(text)
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def synthesize(self, text: str, language: Optional[str] = None, speaker: Union[int, str, None] = None,
                   steps: Optional[int] = None, guidance: Optional[float] = None,
                   speed: float = 1.0, seed: int = 42) -> np.ndarray:
        language = (language or self.languages[0]).lower()
        if language not in self.languages:
            raise ValueError(f"This model speaks {self.languages}, not '{language}'")
        speaker = self.default_speakers.get(language, 0) if speaker is None else self.speaker_id(speaker)
        if not 0 <= speaker < len(self.model.spk_order):
            raise ValueError(f"speaker must be between 0 and {len(self.model.spk_order) - 1}")
        ids = self.encode_text(text, language)
        if len(ids) == 0:
            return np.zeros(0, dtype=np.float32)
        lang_idx = self.model.lang2idx.get(language, 0)
        latents = self.model.generate(ids, lang_idx=lang_idx, speaker=speaker, steps=steps or self.steps,
                                      guidance=self.guidance if guidance is None else guidance,
                                      speed=speed, seed=seed, min_durations=self.min_durations)
        wav = self.vae.decode(latents.T[None]).float().reshape(-1).clamp(-1, 1).cpu().numpy()
        return clean_audio_boundaries(wav, sr=48000) if self.clean_output else wav

    def save(self, path: str, audio: np.ndarray) -> None:
        save_wav(path, audio, 48000)
