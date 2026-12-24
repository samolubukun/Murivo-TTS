"""Download speech data, filter it, align words with Meta MMS and encode it to VAE latents."""
import io
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

from .audio import clean_audio_boundaries
from .config import TrainConfig
from .model import word_layout
from .text import AFRICAN_TO_MMS_ASCII, PAN_AFRICAN_VOCAB, PanAfricanFrontend

WAXAL_CODES = {"ewe": "ewe_tts", "yoruba": "yor_tts", "hausa": "hau_tts", "igbo": "ibo_tts", "swahili": "swa_tts",
               "twi": "twi_tts", "luganda": "lug_tts", "fulfulde": "ful_tts", "luo": "luo_tts"}
DEFAULT_SOURCES = {lang: ["google/WaxalNLP", code] for lang, code in WAXAL_CODES.items()}
DEFAULT_SOURCES["wolof"] = ["galsenai/wolof_tts", None]


def mms_romanize(word: str) -> str:
    """Reduce any orthography to the a-z' alphabet the MMS aligner accepts."""
    word = word.lower().translate(AFRICAN_TO_MMS_ASCII)
    word = "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z']", "", word) or "'"


def word_frames(starts, total_frames: int):
    """Turn word start frames (25 Hz) into a positive frame count per word."""
    n = len(starts)
    bounds = [0]
    for i in range(1, n):
        bounds.append(min(total_frames - (n - i), max(bounds[-1] + 1, starts[i])))
    bounds.append(total_frames)
    return [b - a for a, b in zip(bounds[:-1], bounds[1:])]


class Preparer:
    """Holds the codec and aligner, and turns dataset rows into training samples."""

    def __init__(self, device: torch.device):
        import torchaudio

        from .codec import AudioVAE, AudioVAEConfig
        from huggingface_hub import hf_hub_download

        self.device = device
        with open(hf_hub_download("openbmb/VoxCPM2", "config.json"), encoding="utf-8") as f:
            self.vae = AudioVAE(AudioVAEConfig(**json.load(f)["audio_vae_config"]))
        weights = torch.load(hf_hub_download("openbmb/VoxCPM2", "audiovae.pth"), map_location="cpu", weights_only=True)
        self.vae.load_state_dict(weights.get("state_dict", weights))
        self.vae.to(device).eval().requires_grad_(False)
        bundle = torchaudio.pipelines.MMS_FA
        self.mms = bundle.get_model().to(device).eval().requires_grad_(False)
        self.tokenizer, self.aligner = bundle.get_tokenizer(), bundle.get_aligner()
        self.frontend = PanAfricanFrontend(PAN_AFRICAN_VOCAB)

    def __call__(self, item: dict, language: str):
        """One dataset row -> training sample, or None if it fails a quality check."""
        import soundfile as sf
        import torchaudio.functional as AF

        raw = item.get("text") or item.get("sentence") or item.get("transcription") or ""
        audio = item.get("audio") or {}
        data = audio.get("bytes")
        if not data and audio.get("path") and os.path.exists(audio["path"]):
            data = Path(audio["path"]).read_bytes()
        if (item.get("down_votes") or 0) > (item.get("up_votes") or 0):  # Common Voice reviewers rejected it
            return None
        if not raw or not data or data.startswith(b"\x00\x05\x16\x07"):  # last: macOS "._" metadata rows
            return None
        wav, sr = sf.read(io.BytesIO(data), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = AF.resample(torch.from_numpy(wav), sr, 16000).numpy()
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if not (0.005 <= rms <= 0.45) or not (0.8 <= len(wav) / 16000 <= 16.0):
            return None

        text = self.frontend.normalize_african(raw, lang=language)
        if re.search(r"\d", text) or not (6 <= len(text) <= 160):
            return None
        cw, _ = word_layout(text)
        n_words = max(cw) + 1
        words = [mms_romanize("".join(ch for ch, w in zip(text, cw) if w == i).strip()) for i in range(n_words)]

        with torch.inference_mode():
            emission, _ = self.mms(torch.from_numpy(wav)[None].to(self.device))
        spans = self.aligner(emission[0], self.tokenizer(words))
        if len(spans) != n_words:
            return None
        score = float(np.mean([s.score for word in spans for s in word]))
        start = max(0, spans[0][0].start - 4)
        end = min(emission.shape[1], spans[-1][-1].end + 4)
        clip = wav[start * 320:min(len(wav), end * 320)].copy()
        if len(clip) < int(0.8 * 16000) or not (4 <= len(text) / (len(clip) / 16000) <= 28):
            return None
        clip = clean_audio_boundaries(clip, sr=16000)
        with torch.inference_mode():
            latents = self.vae.encode(torch.from_numpy(clip)[None].to(self.device), sample_rate=16000)[0]
        latents = latents.transpose(0, 1).cpu()
        if latents.shape[0] < n_words:
            return None
        starts = [int(round(max(0, spans[i][0].start - start) / 2.0)) for i in range(n_words)]  # 50 Hz -> 25 Hz
        counts = torch.tensor(word_frames(starts, latents.shape[0]))
        if int(counts.min()) < 1:
            return None
        voice = item.get("speaker_id") or item.get("voice_id") or item.get("gender") or "default"
        return {"text": text, "language": language, "voice": str(voice), "score": score,
                "counts": counts, "latents": latents.clone()}


def cache_path(config: TrainConfig, language: str, stage: int = 1) -> Path:
    if stage == 2:
        return Path(config.data_dir) / f"{language}-conversation-{config.stage2_max_clips}.pt"
    limit = config.max_clips_per_language.get(language, config.max_clips)
    return Path(config.data_dir) / f"{language}-{limit}.pt"


def stage2_languages(config: TrainConfig) -> list:
    return [lang for lang in config.languages if config.stage2_steps and lang in config.stage2_sources]


def prepare_data(config: TrainConfig, stage: int = 1) -> None:
    """Write one cache file per language. Languages already cached are skipped, so it can resume."""
    from datasets import Audio, load_dataset

    languages = config.languages if stage == 1 else stage2_languages(config)
    todo = [lang for lang in languages if not cache_path(config, lang, stage).exists()]
    if not todo:
        return
    random.seed(config.seed)
    Path(config.data_dir).mkdir(parents=True, exist_ok=True)
    preparer = Preparer(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    for language in todo:
        if stage == 1:
            repo, name = config.sources.get(language) or DEFAULT_SOURCES[language]
            limit = config.max_clips_per_language.get(language, config.max_clips)
        else:
            (repo, name), limit = config.stage2_sources[language], config.stage2_max_clips
        stream = load_dataset(repo, name, split="train", streaming=True).cast_column("audio", Audio(decode=False))
        clips, seen, errors = [], 0, 0
        for item in stream:
            if len(clips) >= limit or seen >= 4 * limit + 100:
                break
            seen += 1
            try:
                sample = preparer(item, language)
            except Exception as error:  # one corrupt clip must not end a long preparation run
                errors += 1
                if errors <= 3:
                    print(f"  [{language}] skipped a clip: {type(error).__name__}: {error}")
                continue
            if sample:
                clips.append(sample)
        if len(clips) >= 40:  # the worst-aligned 5% are usually wrong or partial transcripts
            clips = sorted(clips, key=lambda s: s["score"])[len(clips) // 20:]
        if len(clips) < 2:
            raise RuntimeError(f"Only {len(clips)} usable clips for {language} from {repo}")
        random.shuffle(clips)
        target = cache_path(config, language, stage)
        torch.save(clips, target.with_suffix(".tmp"))
        os.replace(target.with_suffix(".tmp"), target)
        seconds = sum(c["latents"].shape[0] for c in clips) / 25
        print(f"  {language:<9} kept {len(clips)} of {seen} clips ({seconds / 3600:.2f} h) from {repo} -> {target}")
