"""Fast checks that need no GPU, downloads or audio files."""
import random
import runpy
from pathlib import Path

import pytest
import torch

from murivo.config import load_config
from murivo.data import word_frames
from murivo.inference import build_model
from murivo.text import PAN_AFRICAN_VOCAB, OctaFrontend, PanAfricanFrontend
from murivo.train import assign_voices, collate, initial_model, losses

ROOT = Path(__file__).resolve().parents[1]
CFG = {"d": 64, "n_heads": 4, "n_layers": 2, "latent_dim": 8, "dur_hidden": 32}


def test_yoruba_tones_are_kept_by_deca_and_removed_by_octa():
    text = "Ẹ kú àárọ̀"
    assert "ú" in PanAfricanFrontend().normalize_african(text, "yoruba")
    assert "ú" not in OctaFrontend(PAN_AFRICAN_VOCAB, "yoruba").normalize(text)


def test_word_frames_stay_positive_and_add_up():
    for starts, total in (([0, 0, 0], 3), ([0, 50, 60], 20), ([0, 5, 9], 30)):
        counts = word_frames(starts, total)
        assert min(counts) >= 1 and sum(counts) == total


@pytest.mark.parametrize("name", ["single_language", "octa", "deca"])
def test_configs_load(name):
    assert load_config(ROOT / "configs" / f"{name}.yaml", smoke=True).steps == 6


def test_set_overrides_win_over_smoke():
    config = load_config(ROOT / "configs" / "single_language.yaml", ["steps=9", "name=hausa"], smoke=True)
    assert config.steps == 9 and config.name == "hausa-smoke"


def english_checkpoint():
    """A tiny checkpoint in the older single-language layout."""
    torch.manual_seed(0)
    vocab = ["<pad>", "<unk>", " ", "a", "b", "d", "o", "."]
    model = build_model({"cfg": CFG, "vocab": vocab, "model": _state(vocab)})
    state = model.state_dict()
    state["spk.weight"] = state.pop("spk_emb.weight")
    for key in ("lang_emb.weight", "spk_proj.weight", "spk_proj.bias"):
        del state[key]
    return {"cfg": CFG, "vocab": vocab, "ema": state}


def _state(vocab):
    from murivo.model import MurivoModel
    return MurivoModel(CFG, vocab, ["english"], ["spk_0"]).state_dict()


def test_old_layout_loads_and_generates():
    model = build_model(english_checkpoint())
    ids = torch.tensor([3, 4, 2, 6, 7])
    latents = model.generate(ids, steps=2, min_durations=False)
    assert latents.shape[1] == CFG["latent_dim"] and torch.isfinite(latents).all()


def test_training_step_from_an_english_checkpoint():
    random.seed(0)
    model = initial_model(english_checkpoint(), ["yoruba", "wolof"])
    clip = lambda lang, voice: {"text": "ba do.", "language": lang, "voice": voice,
                                "counts": torch.tensor([3, 4]), "latents": torch.randn(7, CFG["latent_dim"])}
    data = {"yoruba": [clip("yoruba", "1"), clip("yoruba", "2")], "wolof": [clip("wolof", "female")]}
    names, voices = assign_voices(data, min_clips=1)
    assert len(voices["yoruba"]) == 2 and names[voices["wolof"][0]] == "wolof_female"
    batch = collate(data["yoruba"] + data["wolof"], model, "cpu")
    flow, duration = losses(model, batch, torch.rand(3), torch.randn_like(batch["latents"]))
    (flow + duration).backward()
    assert torch.isfinite(flow) and model.net.text.emb.weight.grad is not None


@pytest.mark.parametrize("key", ["single_language", "octa", "deca"])
def test_notebooks_match_the_source(key):
    script = runpy.run_path(str(ROOT / "scripts" / "make_notebooks.py"))
    saved = (ROOT / "notebooks" / f"kaggle_{key}.ipynb").read_text(encoding="utf-8")
    assert saved == script["render"](key), "run: python scripts/make_notebooks.py"


def test_voices_can_be_picked_by_name_or_number():
    from types import SimpleNamespace

    from murivo.inference import MurivoTTS
    tts = SimpleNamespace(model=SimpleNamespace(spk_order=["1", "2", "Female 1"]))
    assert MurivoTTS.speaker_id(tts, "Female 1") == 2
    assert MurivoTTS.speaker_id(tts, "1") == MurivoTTS.speaker_id(tts, 1) == 1
    with pytest.raises(ValueError):
        MurivoTTS.speaker_id(tts, "nobody")
