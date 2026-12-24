"""Build the Kaggle notebooks from the package source.

Each notebook is self-contained and runs end to end: the full training code is written out in its cells.
Edit the files in murivo/ or configs/, then run this script; a test fails if the notebooks are out of date.
"""
import json
import pprint
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Order matters: each section only needs the ones above it by the time it runs.
SECTIONS = [
    ("config", "Training configuration"),
    ("text", "Text processing"),
    ("audio", "Audio helpers"),
    ("codec", "VoxCPM2 audio codec (48 kHz)"),
    ("model", "The model: flow-matching Diffusion Transformer"),
    ("inference", "Loading checkpoints and synthesis"),
    ("data", "Data: download, filter, align, encode"),
    ("train", "Training, stage two and samples"),
]

NOTEBOOKS = {
    "single_language": "Train one language",
    "octa": "Train the eight Octa languages together",
    "deca": "Train the ten DeCA languages together",
}

SENTENCES = {
    "swahili": "Habari za asubuhi! Huu ni mfumo wa kisasa wa kutoa sauti nzuri.",
    "hausa": "Sannu, barka da zuwa! Wannan sabuwar murya ce mai kyau da sauri.",
    "yoruba": "Ẹ kú àárọ̀ o! Murivo tuntun n sọ̀rọ̀ pẹ̀lú ohùn tó dán.",
    "igbo": "Nnọọ nwanne m! Ka anyị mee ihe ga-eme ka obodo anyị na-aga n'ihu.",
    "luganda": "Wasuze otyano! Tukusanyukidde nnyo leero wano.",
    "fulfulde": "Jam waali! No mbaddaa, min njetti Allah e jam.",
    "luo": "Oyawore! Idhi nade e kindeni moro ka moro.",
    "twi": "Akwaaba! Yɛfrɛ me Kofi, mepɛ sɛ meka Twi kasa yi yie.",
    "ewe": "Miawoe zɔ! Evegbe nye gbe dzeani aɖe le Afrika.",
    "wolof": "Nanga def! Jàmm nga am? Lii dafa neex lool ci làmmiñu wolof.",
}

SETUP = '''
%pip install -q "pydantic>=2" "datasets>=2.19" soundfile pyyaml huggingface_hub

import glob, os, shutil, time
from pathlib import Path

NOTEBOOK_STARTED = time.time()

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("No HF_TOKEN secret; continuing without one.")

# To resume, attach an earlier version's output as input: its runs/ and data/ are copied back here.
for folder in ("runs", "data"):
    for old in glob.glob(f"/kaggle/input/**/{folder}", recursive=True):
        shutil.copytree(old, folder, dirs_exist_ok=True)
        print("restored", old)
'''

PREPARE = '''
config = load_config("config.yaml")
prepare_data(config)

data, val, speaker_names, voices = load_splits(config)
print(f"{'language':<10}{'train':>7}{'held out':>10}{'hours':>8}{'voices':>8}")
for language in config.languages:
    hours = sum(c["latents"].shape[0] for c in data[language]) / 25 / 3600
    print(f"{language:<10}{len(data[language]):>7}{len(val[language]):>10}{hours:>8.2f}{len(voices[language]):>8}")
'''

TRAIN = '''
# Stop early enough that Kaggle keeps the output; run the notebook again to resume.
hours_left = 11.0 - (time.time() - NOTEBOOK_STARTED) / 3600
config = load_config("config.yaml", [f"max_hours={max(0.5, hours_left):.2f}"])
train(config)
'''

SAMPLES = '''
from IPython.display import Audio, display

samples = make_samples(load_config("config.yaml"))
for language in config.languages:
    print(language, "- recording (through the codec), then the model")
    display(Audio(str(samples / f"{language}_reference.wav")))
    display(Audio(str(samples / f"{language}_synthesis.wav")))
'''

PUBLISH = '''
PUSH_TO = ""  # e.g. "your-name/my-murivo-model"; needs an HF_TOKEN secret with write access

if PUSH_TO:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(PUSH_TO, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=f"runs/{config.name}/model.pt", path_in_repo="model.pt", repo_id=PUSH_TO)
    print("uploaded to", PUSH_TO)
'''


def cell(kind, text):
    base = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def module_source(name):
    """A package module as notebook code: imports of sibling modules are dropped, everything shares one namespace."""
    source = (ROOT / "murivo" / f"{name}.py").read_text(encoding="utf-8")
    return re.sub(r"^[ \t]*from \.\w* import .*\n", "", source, flags=re.MULTILINE)


def settings_code(key):
    values = yaml.safe_load((ROOT / "configs" / f"{key}.yaml").read_text(encoding="utf-8"))
    lines = []
    if key == "single_language":
        lines.append('LANGUAGE = "yoruba"  # swahili, hausa, yoruba, igbo, luganda, fulfulde, luo, twi, ewe, wolof\n')
    lines.append("SETTINGS = " + pprint.pformat(values, width=110, sort_dicts=False))
    if key == "single_language":
        lines.append('SETTINGS.update(name=LANGUAGE, languages=[LANGUAGE])')
    lines.append('\nimport yaml\nPath("config.yaml").write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")')
    return "\n".join(lines)


def notebook(key):
    stage_two = "\n5. Stage two: conversational timing (Yoruba, Hausa, Igbo)" if key == "single_language" else ""
    cells = [
        cell("markdown", f"""
# Murivo-TTS: {NOTEBOOKS[key]}

Runs end to end, with the complete code in the cells, so there is nothing to clone.

**Starts from:** the released Murivo English model, downloaded automatically. To start from another model, change
`base` in the settings cell (`octa`, `deca`, `yoruba`, ... or the path to your own checkpoint).


1. Setup and settings
2. A quick check with a few clips
3. Download, filter, word-align and encode the data
4. Train: backbone frozen first, then everything{stage_two}
- Listen to every language, try your own sentences, and optionally upload the model

**Before running:** turn on a GPU and Internet in the notebook settings. If a download asks you to sign in,
add a secret called `HF_TOKEN`.

Kaggle sessions end after about 12 hours. Training saves as it goes and stops by itself first. To continue,
save the notebook version, add its output as an input, and run it again.

**This recipe has not been run at full length yet.** Step counts are starting points."""),
        cell("markdown", "## Setup"),
        cell("code", SETUP),
        cell("markdown", "## Settings\nChange these to control the run."),
        cell("code", settings_code(key)),
    ]
    for name, heading in SECTIONS:
        cells += [cell("markdown", f"## {heading}"), cell("code", module_source(name))]
    sentences = pprint.pformat(SENTENCES, width=110, sort_dicts=False)
    cells += [
        cell("markdown", "## Run: quick check\nA few clips and steps, to catch problems before the long run."),
        cell("code", 'train(load_config("config.yaml", smoke=True))'),
        cell("markdown", "## Run: prepare the data"),
        cell("code", PREPARE),
        cell("markdown", "## Run: train"),
        cell("code", TRAIN),
        cell("markdown", "## Listen: held-out recordings and the model"),
        cell("code", SAMPLES),
        cell("markdown", "## Try your own sentences"),
        cell("code", f"""
SENTENCES = {sentences}

tts = MurivoTTS(f"runs/{{config.name}}/model.pt")
for language in config.languages:
    print(language, SENTENCES[language])
    display(Audio(tts.synthesize(SENTENCES[language], language=language), rate=48000))"""),
        cell("markdown", "## Upload the model (optional)"),
        cell("code", PUBLISH),
    ]
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "accelerator": "GPU"}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}


def render(key):
    return json.dumps(notebook(key), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    for key in NOTEBOOKS:
        path = ROOT / "notebooks" / f"kaggle_{key}.ipynb"
        path.write_text(render(key), encoding="utf-8", newline="\n")
        print("wrote", path.relative_to(ROOT))
