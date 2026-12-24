"""Training configuration."""
from dataclasses import dataclass, field, fields
from typing import Dict, List

import yaml

LANGUAGES = ["swahili", "hausa", "yoruba", "igbo", "luganda", "fulfulde", "luo", "twi", "ewe", "wolof"]


@dataclass
class TrainConfig:
    name: str
    languages: List[str]
    base: str = "english"            # release name or checkpoint path to start from
    data_dir: str = "data"
    out_dir: str = "runs"
    max_clips: int = 3000            # per language
    max_clips_per_language: Dict[str, int] = field(default_factory=dict)
    sources: Dict[str, list] = field(default_factory=dict)  # language -> [hf_repo, config or null]
    steps: int = 10000
    freeze_steps: int = 500          # backbone frozen while text and durations adapt
    batch_size: int = 16
    lr_freeze: float = 1e-4
    lr: float = 2e-5
    lr_text: float = 1e-4
    lr_embed: float = 2.5e-4
    warmup_steps: int = 200
    save_every: int = 1000
    # Optional second stage: conversational pacing. Only the text encoder and duration predictor learn.
    stage2_steps: int = 0
    stage2_lr: float = 1e-5
    stage2_max_clips: int = 2500
    stage2_sources: Dict[str, list] = field(default_factory=dict)  # language -> [hf_repo, config or null]
    max_hours: float = 0.0           # stop cleanly after this long (0 = no limit)
    seed: int = 1234
    smoke: bool = False


def load_config(path: str, overrides=(), smoke: bool = False) -> TrainConfig:
    with open(path, encoding="utf-8") as f:
        values = yaml.safe_load(f)
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if isinstance(values.get("languages"), str):
        values["languages"] = [values["languages"]]
    if smoke:  # small values first, so that --set can still change any of them
        values.update(smoke=True, name=f"{values['name']}-smoke", max_clips=8, max_clips_per_language={},
                      steps=6, freeze_steps=3, warmup_steps=2, batch_size=2, save_every=3,
                      stage2_steps=min(3, values.get("stage2_steps", 0)), stage2_max_clips=8)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got '{item}'")
        values[key] = yaml.safe_load(value)
    if smoke and not values["name"].endswith("-smoke"):
        values["name"] += "-smoke"
    config = TrainConfig(**values)
    bad = [lang for lang in config.languages if lang not in LANGUAGES]
    if bad:
        raise ValueError(f"Unsupported languages {bad}; choose from {LANGUAGES}")
    return config
