"""Train every configured language together, from one starting checkpoint."""
import copy
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .data import cache_path, prepare_data, stage2_languages
from .model import MurivoModel, frame_layout, word_layout_from_ids
from .text import PAN_AFRICAN_VOCAB

SPEAKER_SLOTS = 128
BACKBONE = ("net.blocks.", "net.in_proj.", "net.out_proj.", "net.t_embed.", "net.ada_shared.", "net.ada_out.")
# Closest existing letter for characters an English checkpoint has never seen.
NEAREST_LETTER = {"ɓ": "b", "ɗ": "d", "ƙ": "k", "ƴ": "y", "ɖ": "d", "ƒ": "f", "ɣ": "g", "ʋ": "v", "ɲ": "n",
                  "ŋ": "n", "ɔ": "o", "ɛ": "e"}


def initial_model(base: dict, languages: list) -> MurivoModel:
    """A fresh multi-language model carrying over the starting checkpoint's network weights."""
    state = dict(base.get("ema") or base["model"])
    speakers = state.pop("spk.weight", None)
    speakers = state.get("spk_emb.weight", speakers)
    vocab = list(base["vocab"])
    vocab += [c for c in PAN_AFRICAN_VOCAB if c not in vocab]
    model = MurivoModel(base["cfg"], vocab, languages, [f"spk_{i}" for i in range(SPEAKER_SLOTS)])
    target = model.state_dict()
    for key, value in state.items():
        if key.startswith("net.") and key != "net.text.emb.weight":
            target[key] = value.float()  # a shape mismatch fails in load_state_dict below
    old = state["net.text.emb.weight"].float()
    target["net.text.emb.weight"][:len(old)] = old
    stoi = {c: i for i, c in enumerate(vocab)}
    for char in vocab[len(old):]:
        near = NEAREST_LETTER.get(char)
        if near in stoi and stoi[near] < len(old):
            target["net.text.emb.weight"][stoi[char]] = old[stoi[near]]
    target["spk_emb.weight"][:] = speakers[0].float()
    for name in ("lat_mean", "lat_std"):
        value = base[name] if name in base else state.get(name)
        if value is not None:
            target[name] = value.float()
    model.load_state_dict(target)
    return model


def assign_voices(data: dict, min_clips: int = 20):
    """One speaker slot per recorded voice; rare voices of a language share one slot."""
    names, voices = [], {}
    for language, clips in data.items():
        counts = Counter(c["voice"] for c in clips)
        for voice, n in counts.most_common():
            label = f"{language}_{voice}" if n >= min_clips else f"{language}_other"
            if label not in names:
                names.append(label)
                voices.setdefault(language, []).append(len(names) - 1)
            for clip in clips:
                if clip["voice"] == voice:
                    clip["speaker"] = names.index(label)
    if len(names) > SPEAKER_SLOTS:
        raise RuntimeError(f"{len(names)} voices exceed {SPEAKER_SLOTS} speaker slots")
    return names + [f"spk_{i}" for i in range(len(names), SPEAKER_SLOTS)], voices


def collate(items, model: MurivoModel, device) -> dict:
    stoi = model.net.stoi
    encoded = [[stoi.get(c, stoi["<unk>"]) for c in it["text"]] for it in items]
    B, L, T = len(items), max(map(len, encoded)), max(it["latents"].shape[0] for it in items)
    out = {k: torch.zeros(B, L, dtype=torch.long) for k in ("ids", "cw", "wstart")}
    out["mask"] = torch.zeros(B, L, dtype=torch.bool)
    out["dur"] = torch.zeros(B, L)
    out["fw"] = torch.zeros(B, T, dtype=torch.long)
    out["fp"] = torch.zeros(B, T)
    out["fmask"] = torch.zeros(B, T, dtype=torch.bool)
    out["latents"] = torch.zeros(B, T, items[0]["latents"].shape[1])
    out["lang"] = torch.tensor([model.lang2idx[it["language"]] for it in items])
    out["spk"] = torch.tensor([it["speaker"] for it in items])
    for b, (it, ids) in enumerate(zip(items, encoded)):
        n, t = len(ids), it["latents"].shape[0]
        ids = torch.tensor(ids)
        out["ids"][b, :n], out["mask"][b, :n] = ids, True
        cw, ws = word_layout_from_ids(ids[None], stoi)
        out["cw"][b, :n], out["wstart"][b, :n] = cw[0], ws[0]
        fw, fp = frame_layout(it["counts"])
        out["latents"][b, :t], out["fmask"][b, :t] = it["latents"], True
        out["fw"][b, :t], out["fp"][b, :t] = fw, fp
        chars = torch.bincount(cw[0], minlength=len(it["counts"])).clamp(min=1)
        out["dur"][b, :n] = (it["counts"].float() / chars.float())[cw[0]]
    return {k: v.to(device) for k, v in out.items()}


def losses(model: MurivoModel, batch: dict, t, noise, drop_speaker=False, drop_condition=False):
    x1 = (batch["latents"] - model.lat_mean) / model.lat_std.clamp(min=1e-5)
    xt = (1 - t[:, None, None]) * noise + t[:, None, None] * x1
    cond = model._condition(batch["ids"], batch["mask"], batch["cw"], batch["wstart"], batch["fw"], batch["fp"],
                            spk=None if drop_speaker else batch["spk"], lang=batch["lang"])
    if drop_condition:
        cond = torch.zeros_like(cond)
    pred = model._velocity(xt, cond, t, batch["fmask"])
    flow = F.mse_loss(pred[batch["fmask"]], (x1 - noise)[batch["fmask"]])
    durations = model.net.text_stage(batch["ids"], batch["mask"])[1]
    return flow, F.smooth_l1_loss(durations[batch["mask"]], batch["dur"][batch["mask"]])


@torch.inference_mode()
def validate(model, items, device) -> float:
    batch = collate(items, model, device)
    generator = torch.Generator(device).manual_seed(7)
    noise = torch.randn(batch["latents"].shape, device=device, generator=generator)
    total = 0.0
    for t in (0.2, 0.5, 0.8):
        total += losses(model, batch, torch.full((len(items),), t, device=device), noise)[0].item() / 3
    return total


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_splits(config: TrainConfig):
    """Cached clips split into training and held-out sets, with a speaker slot on every clip."""
    data = {lang: torch.load(cache_path(config, lang), weights_only=True) for lang in config.languages}
    speaker_names, voices = assign_voices(data)
    val = {}
    for language, clips in data.items():
        n_val = max(1, min(16, len(clips) // 10))
        val[language], data[language] = clips[:n_val], clips[n_val:]
    return data, val, speaker_names, voices


def duration_finetune(model: MurivoModel, config: TrainConfig, device) -> MurivoModel:
    """Stage two: learn conversational timing without touching the acoustic backbone."""
    prepare_data(config, stage=2)
    clips = []
    for language in stage2_languages(config):
        clips += torch.load(cache_path(config, language, stage=2), weights_only=True)
    for clip in clips:
        clip["speaker"] = 0  # the duration predictor does not depend on the speaker
    model = copy.deepcopy(model).requires_grad_(False).train()
    params = list(model.net.text.parameters()) + list(model.net.chardur.parameters())
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(params, lr=config.stage2_lr, betas=(0.9, 0.99), weight_decay=1e-3)
    for step in range(1, config.stage2_steps + 1):
        batch = collate(random.sample(clips, min(config.batch_size, len(clips))), model, device)
        durations = model.net.text_stage(batch["ids"], batch["mask"])[1]
        loss = F.smooth_l1_loss(durations[batch["mask"]], batch["dur"][batch["mask"]])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % 100 == 0 or config.smoke:
            print(f"stage 2 step {step}/{config.stage2_steps} dur={loss.item():.4f}")
    return model.eval()


def make_samples(config: TrainConfig) -> Path:
    """For each language, a held-out recording (through the codec) next to the model reading the same text."""
    from .audio import save_wav
    from .inference import MurivoTTS

    run = Path(config.out_dir) / config.name
    _, val, _, _ = load_splits(config)
    tts = MurivoTTS(str(run / "model.pt"))
    out = run / "samples"
    out.mkdir(exist_ok=True)
    for language, clips in val.items():
        clip = clips[0]
        reference = tts.vae.decode(clip["latents"].T[None].to(tts.device)).float().reshape(-1).clamp(-1, 1).cpu().numpy()
        save_wav(out / f"{language}_reference.wav", reference)
        save_wav(out / f"{language}_synthesis.wav",
                 tts.synthesize(clip["text"], language=language, speaker=clip["speaker"]))
        print(f"  {language:<9} {clip['text']}")
    print(f"samples: {out}")
    return out


def train(config: TrainConfig) -> Path:
    """Runs (or resumes) training and returns the path of the inference checkpoint."""
    from huggingface_hub import hf_hub_download

    from .inference import RELEASES, load_checkpoint

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(config.out_dir) / config.name
    run.mkdir(parents=True, exist_ok=True)
    last = run / "last.pt"

    started = time.time()  # data preparation counts against max_hours too
    prepare_data(config)
    data, val, speaker_names, voices = load_splits(config)
    for language in config.languages:
        print(f"  {language:<9} train={len(data[language])} val={len(val[language])} voices={len(voices[language])}")

    release = RELEASES.get(config.base)
    base = load_checkpoint(hf_hub_download(release.repo, release.filename) if release else config.base)
    model = initial_model(base, config.languages)
    model.spk_order = speaker_names
    model.to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    groups = {"backbone": [], "text": [], "embed": [], "other": []}
    for name, p in model.named_parameters():
        key = ("backbone" if name.startswith(BACKBONE) else "embed" if name.startswith(("spk_", "lang_"))
               else "text" if name == "net.text.emb.weight" else "other")
        groups[key].append(p)
    rates = {"backbone": config.lr, "text": config.lr_text, "embed": config.lr_embed, "other": config.lr}
    frozen_rates = {"backbone": 0.0, "text": config.lr_freeze, "embed": config.lr_embed, "other": config.lr_freeze}
    optimizer = torch.optim.AdamW(
        [{"params": p, "name": k, "weight_decay": 0.0 if k in ("text", "embed") else 1e-2} for k, p in groups.items()],
        betas=(0.9, 0.98))

    step = 0
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["speakers"] != speaker_names or state["languages"] != config.languages:
            raise RuntimeError(f"{last} was made with different data or languages; use a new 'name' or delete it")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resuming from step {step}")

    def export(path: Path, source=None) -> None:
        weights = {k: v.half() if v.is_floating_point() else v for k, v in (source or ema).state_dict().items()}
        _atomic_save({"cfg": model.cfg, "vocab": model.vocab, "lang_order": config.languages,
                      "spk_order": speaker_names, "voices": voices, "frontend": "pan_african",
                      "min_durations": True, "step": step, "ema": weights}, path)

    def checkpoint() -> None:
        _atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                      "step": step, "speakers": speaker_names, "languages": config.languages}, last)
        export(run / "model.pt")

    n_languages = len(config.languages)
    while step < config.steps:
        step += 1
        frozen = step <= config.freeze_steps
        warm = min(1.0, step / max(1, config.warmup_steps))
        progress = max(0, step - config.freeze_steps) / max(1, config.steps - config.freeze_steps)
        scale = warm if frozen else 0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = (frozen_rates if frozen else rates)[group["name"]] * scale
        for p in groups["backbone"]:
            p.requires_grad_(not frozen)

        # Languages take turns, so every language gets the same share of training.
        first = (step - 1) * config.batch_size
        picks = [config.languages[(first + i) % n_languages] for i in range(config.batch_size)]
        batch = collate([random.choice(data[lang]) for lang in picks], model, device)
        t = torch.rand(len(picks), device=device)
        noise = torch.randn_like(batch["latents"])
        flow, duration = losses(model, batch, t, noise, drop_speaker=random.random() < 0.1,
                                drop_condition=random.random() < 0.1)
        loss = flow + duration
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss became non-finite at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for average, current in zip(ema.parameters(), model.parameters()):
                average.lerp_(current, 1 - decay)

        if step % 100 == 0 or config.smoke:
            print(f"step {step}/{config.steps} flow={flow.item():.4f} dur={duration.item():.4f}")
        out_of_time = config.max_hours and time.time() - started > config.max_hours * 3600
        if step % config.save_every == 0 or step == config.steps or out_of_time:
            print("  held-out flow: " + "  ".join(f"{k}={validate(ema, v, device):.3f}" for k, v in val.items()))
            checkpoint()
        if out_of_time:
            print(f"stopping at step {step} (max_hours reached); run the same command to resume")
            break

    export(run / "model.pt")
    if step >= config.steps and stage2_languages(config):
        export(run / "model.pt", duration_finetune(ema, config, device))
    print(f"inference checkpoint: {run / 'model.pt'}")
    return run / "model.pt"
