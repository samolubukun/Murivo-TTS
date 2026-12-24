<p align="center"><img src="assets/banner.jpg" alt="Murivo-TTS" width="100%"></p>

# Murivo-TTS

Compact 48 kHz text-to-speech for African languages and English: a ~21M-parameter flow-matching
Diffusion Transformer (DiT) that generates [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) audio latents.

[![CI](https://github.com/samolubukun/Murivo-TTS/actions/workflows/ci.yml/badge.svg)](https://github.com/samolubukun/Murivo-TTS/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97-models-orange)](https://huggingface.co/samuelolubukun)

This repository has inference for every released Murivo model, and training recipes to build your own for one
language or many.

## Contents

- [Highlights](#highlights)
- [Models](#models)
- [Installation](#installation)
- [Synthesis](#synthesis)
- [Writing text the models read well](#writing-text-the-models-read-well)
- [Benchmarks](#benchmarks)
- [How it works](#how-it-works)
- [Training](#training)
- [Kaggle notebooks](#kaggle-notebooks)
- [Data](#data)
- [Configuration reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Project layout and development](#project-layout-and-development)
- [Responsible use](#responsible-use)
- [License, credits and citation](#license-credits-and-citation)

## Highlights

- **Small:** about 21 million parameters in the acoustic model (the audio codec is downloaded separately).
- **48 kHz** output.
- **11 languages** across the released models: English and ten African languages.
- **One API** for single-language and multilingual checkpoints, released or self-trained.
- **Open training:** data preparation, word alignment and training are all here, in a package and in notebooks.

## Models

| Name | Languages | Voice slots | Sampling steps | Weights |
| :--- | :--- | :---: | :---: | :--- |
| `english` | English | 1 | 20 | [murivo-tts-21m-english](https://huggingface.co/samuelolubukun/murivo-tts-21m-english) |
| `yoruba` | Yorùbá | 1 | 20 | [murivo-tts-21m-yoruba](https://huggingface.co/samuelolubukun/murivo-tts-21m-yoruba) |
| `hausa` | Hausa | 1 | 20 | [murivo-tts-21m-hausa](https://huggingface.co/samuelolubukun/murivo-tts-21m-hausa) |
| `igbo` | Igbo | 1 | 20 | [murivo-tts-21m-igbo](https://huggingface.co/samuelolubukun/murivo-tts-21m-igbo) |
| `octa` | Swahili, Hausa, Yorùbá, Igbo, Luganda, Fulfulde, Luo, Twi | 41 | 20 | [murivo-tts-octa-21m](https://huggingface.co/samuelolubukun/murivo-tts-octa-21m) |
| `deca` | the Octa eight, plus Ewe and Wolof | 128 (not all trained) | 32 | [murivo-tts-deca-21m](https://huggingface.co/samuelolubukun/murivo-tts-deca-21m) |

Each model card has audio samples. **Which one should I use?** For English, Yorùbá, Hausa or Igbo alone, try the
single-language model. For the other African languages, or several in one app, use `octa` or `deca`.

## Installation

Requires Python 3.10 or newer. A GPU is optional for synthesis and needed in practice for training.

```bash
git clone https://github.com/samolubukun/Murivo-TTS
cd Murivo-TTS
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .                 # synthesis only
pip install -e ".[train]"        # adds data preparation and training
```

For a particular CUDA build, install PyTorch first by following [pytorch.org](https://pytorch.org/get-started/locally/).
Model weights and the codec download on first use and are cached by `huggingface_hub`.

## Synthesis

### Command line

```bash
murivo synthesize --model deca --lang wolof --text "Nanga def! Jàmm nga am?" --out wolof.wav
```

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--model` | `deca` | a name from the table above, or a path to a `.pt` checkpoint |
| `--text` | required | what to say |
| `--lang` | the model's first language | one of the model's languages |
| `--speaker` | the language's default voice | voice slot number (from 0) or voice name |
| `--speed` | `1.0` | above 1 is faster, below 1 is slower |
| `--steps` | per model | sampling steps: more is slower |
| `--seed` | `42` | change it for a different take of the same sentence |
| `--device` | GPU if available | `cpu`, `cuda`, `cuda:1`, … |
| `--out` | `output.wav` | output file |

### Python

```python
from murivo import MurivoTTS

tts = MurivoTTS("octa")                      # or MurivoTTS("runs/my-run/model.pt")
print(tts.languages)

audio = tts.synthesize(
    "Habari za asubuhi, karibu sana.",
    language="swahili",
    speaker=None,      # None = the language's default voice
    speed=1.0,
    seed=42,
    guidance=None,     # None = the model's default; higher follows the text more strictly
)                      # 48 kHz mono float32 NumPy array
tts.save("swahili.wav", audio)
```

Load the model once and reuse it. For long passages, split the text into sentences and join the audio:

```python
import re
import numpy as np

long_text = "Sannu da zuwa. Yaya aiki? Mun gode."
tts = MurivoTTS("hausa")
pause = np.zeros(int(0.25 * 48000), dtype=np.float32)
sentences = [s for s in re.split(r"(?<=[.!?])\s+", long_text) if s]
audio = np.concatenate([part for s in sentences for part in (tts.synthesize(s), pause)])
tts.save("passage.wav", audio)
```

### Voices

`octa` and `deca` hold several voices. Leaving `speaker` unset picks a default voice for the language. For `octa`
those defaults were chosen by measuring which slot best fits real recordings of each language, so they differ from
the numbering on its model card.

You can also pick a voice by name, such as `speaker="Female 1"` or `--speaker yoruba_fleurs_spk1`.
`tts.model.spk_order` lists a model's names. A value made only of digits is always read as the slot number.

## Writing text the models read well

| Topic | Advice |
| :--- | :--- |
| Numbers | Write them as words. Only the Hausa processing converts some digits itself. |
| Yorùbá tones | Keep tone marks for `yoruba` and `deca`. `octa` removes them. |
| Special letters | Use the real letters (ẹ ọ ṣ, ɓ ɗ ƙ, ɖ ƒ ɣ ŋ ɔ ɛ). Characters a model does not know are dropped. |
| Punctuation | End sentences with `.`, `?` or `!` and use commas where you want the phrasing to break. |
| Length | One sentence per call works best. |
| English | Words are converted to phonemes with a pronunciation dictionary; unusual names may be mispronounced. |

## Benchmarks

These figures are **copied from the model cards**. This repository does not re-run them. Test sets and speech
recognisers differ between models, so compare rows with care.

**Single-language models** (error rates: lower is better)

| Model | Test set | Word error | Character error | Word error on real human recordings |
| :--- | :--- | :---: | :---: | :---: |
| English | FLEURS `en_us`, 100 sentences | 15.0% | 7.6% | 4.5% |
| Yorùbá | FLEURS `yo_ng`, 100 sentences | 79.6% | 21.8% | 58.3% |
| Hausa | FLEURS `ha_ng`, 100 sentences | 65.4% | 23.6% | 25.0% |
| Igbo | FLEURS `ig_ng`, 100 sentences | 60.3% | 23.2% | 42.2% |

**Octa** (accuracy: higher is better)

| Language | Test set | Character accuracy | Word accuracy |
| :--- | :--- | :---: | :---: |
| Swahili | FLEURS | 95.1% | 79.6% |
| Luo | FLEURS | 92.8% | 65.5% |
| Fulfulde | FLEURS | 89.2% | 58.5% |
| Hausa | FLEURS | 88.2% | 51.6% |
| Luganda | FLEURS | 87.4% | 43.8% |
| Igbo | FLEURS | 83.3% | 49.8% |
| Twi | WaxalNLP holdout | 82.6% | 37.2% |
| Yorùbá | FLEURS | 62.1% (81.0% ignoring tones) | 18.5% |

**DeCA** has not been benchmarked. Its model card compares its audio with real recordings, so you can judge by ear.

## How it works

```mermaid
flowchart LR
    A[Text] --> B[Language text processing]
    B --> C[Text encoder]
    C --> D[Duration predictor]
    D --> E[Word-level aligner]
    V[Voice and language embeddings] --> E
    E --> F[DiT flow matching<br/>noise to latents]
    F --> G[VoxCPM2 decoder]
    G --> H[48 kHz audio]
```

1. **Text processing** cleans the text for its language (English is turned into phonemes).
2. The **text encoder** reads characters, and the **duration predictor** decides how long each one lasts.
3. The **aligner** spreads that information over audio frames (25 per second), staying near the current word,
   and adds the voice and language.
4. The **DiT** (8 layers, width 384, 6 attention heads) turns random noise into 64-dimensional audio latents over a
   few flow-matching steps.
5. The frozen **VoxCPM2 AudioVAE** decodes the latents into a waveform.

The released checkpoints are distilled for few-step sampling.

## Training

All recipes start from the Murivo English model. The multi-language recipes train **every language together in one run**.

> **These recipes are not the history of the released models**, which were built in several fine-tuning stages (see
> each model card). The recipes here are a simpler, repeatable version that has **not yet been run at full length**.
> Do not expect them to match the released quality without tuning; step counts are starting points.

| Recipe | Config | Languages | Clips per language | Steps |
| :--- | :--- | :--- | :---: | :---: |
| One language | [`single_language.yaml`](configs/single_language.yaml) | your choice (default Yorùbá) | 3,000 | 5,000, plus 1,800 in stage two |
| Octa set | [`octa.yaml`](configs/octa.yaml) | 8 | 2,000 | 30,000 |
| DeCA set | [`deca.yaml`](configs/deca.yaml) | 10 | 2,000 (Wolof 3,000) | 40,000 |

```bash
pip install -e ".[train]"
murivo train --config configs/single_language.yaml --smoke      # tiny run: checks your setup
murivo train --config configs/single_language.yaml              # the real run
murivo synthesize --model runs/yoruba/model.pt --lang yoruba --text "Ẹ kú àárọ̀" --out test.wav
```

Common changes, without editing files:

```bash
# Another language
murivo train --config configs/single_language.yaml --set languages=hausa --set name=hausa
# Any subset of languages, trained together
murivo train --config configs/deca.yaml --set "languages=[yoruba, igbo, ewe]" --set name=three
# Less GPU memory, or a time limit
murivo train --config configs/octa.yaml --set batch_size=8 --set max_hours=10
```

Supported language names: `swahili`, `hausa`, `yoruba`, `igbo`, `luganda`, `fulfulde`, `luo`, `twi`, `ewe`, `wolof`.

### What a run does

1. **Prepare.** Streams each dataset, rejects unusable clips, aligns words with Meta MMS, drops the worst-aligned 5%
   and caches VoxCPM2 latents. Run it alone with `murivo prepare --config …`.
2. **Warm up.** The DiT backbone is frozen while the text encoder, duration predictor and voices adapt.
3. **Joint training.** Everything trains. Languages take turns so each gets an equal share, and a moving average of the
   weights is kept.
4. **Stage two** (single-language recipe: Yorùbá, Hausa, Igbo). Only the text encoder and duration predictor train,
   on Nigerian Common Voice, for conversational timing.
5. **Samples.** For each language, a held-out recording and the model's reading of the same text.

A clip is rejected if it is shorter than 0.8 s or longer than 16 s, nearly silent or very loud, has digits in its
text, has text outside 6 to 160 characters, has an implausible speaking rate, fails word alignment, or was voted down
by Common Voice reviewers.

### Outputs

```
data/<language>-<clips>.pt         prepared clips, reused by later runs
runs/<name>/model.pt               the model to use for synthesis
runs/<name>/last.pt                training state, for resuming
runs/<name>/samples/               <language>_reference.wav and <language>_synthesis.wav
```

Run the same command again to resume. The `held-out flow` number in the log should fall over time, but it is no
substitute for listening to the samples.

## Kaggle notebooks

The notebooks are self-contained: all the training code is in their cells, so you do not clone this repository
or Rápido. Each one is run on its own.

**Where training starts:** all three download the released **Murivo English** model and train from it. The Octa and
DeCA notebooks do **not** start from the released Octa or DeCA weights; the names refer to their language sets.
To start from another model, change `base` in the notebook's settings cell to `yoruba`, `octa`, `deca` or the path
to your own checkpoint.

| Notebook | Trains |
| :--- | :--- |
| [`kaggle_single_language`](notebooks/kaggle_single_language.ipynb) | one language, both stages |
| [`kaggle_octa`](notebooks/kaggle_octa.ipynb) | eight languages together |
| [`kaggle_deca`](notebooks/kaggle_deca.ipynb) | ten languages together |

1. Upload the notebook to Kaggle and turn on **GPU** and **Internet**.
2. If a download asks you to sign in, add a Kaggle secret called `HF_TOKEN`.
3. Run all cells. A quick check runs first, then data preparation, training and samples.
4. To upload your model to Hugging Face, set `PUSH_TO` in the last cell (needs a token with write access).

Training stops by itself before Kaggle's session limit. To continue, save the notebook version, attach its output as
an input and run it again.

The notebooks are generated from `murivo/` and `configs/`. To change them, edit those and run
`python scripts/make_notebooks.py`.

## Data

| Used by | Source |
| :--- | :--- |
| Multi-language recipes, nine languages | [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) TTS subsets |
| Wolof | [`galsenai/wolof_tts`](https://huggingface.co/datasets/galsenai/wolof_tts) |
| Single-language Yorùbá, Hausa, Igbo, stage one | [`multilingual-tts/open-bible`](https://huggingface.co/datasets/multilingual-tts/open-bible) |
| Single-language Yorùbá, Hausa, Igbo, stage two | [Nigerian Common Voice](https://huggingface.co/datasets/benjaminogbonna/nigerian_common_voice_dataset) |

**Your own data:** point a language at another Hugging Face dataset in the config, as `[repository, configuration]`
(use `null` if it has no configurations):

```yaml
sources:
  yoruba: [your-name/your-yoruba-speech, null]
```

It needs a `train` split with an `audio` column and a `text` (or `sentence` / `transcription`) column.
A `speaker_id`, `voice_id` or `gender` column, if present, is used to separate voices.

**Fulfulde has much less usable data than the others.** In a test run only about one in eight WaxalNLP rows passed the
checks; many have no transcript, are not audio, or are too long. Expect a few hundred clips, or add another source.

Dataset licences differ and can restrict how you release a model: check them before publishing.

## Configuration reference

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `name` | required | run name; outputs go to `runs/<name>/` |
| `languages` | required | languages to train |
| `base` | `english` | released model name or checkpoint path to start from |
| `data_dir`, `out_dir` | `data`, `runs` | where prepared data and runs are written |
| `max_clips` | 3000 | clips to keep per language |
| `max_clips_per_language` | `{}` | overrides for particular languages |
| `sources` | `{}` | dataset overrides per language |
| `steps` | 10000 | stage one training steps |
| `freeze_steps` | 500 | steps with the DiT backbone frozen |
| `warmup_steps` | 200 | learning-rate warm-up |
| `batch_size` | 16 | clips per step |
| `lr`, `lr_freeze` | 2e-5, 1e-4 | learning rate after and during the freeze |
| `lr_text`, `lr_embed` | 1e-4, 2.5e-4 | rates for character embeddings and voice/language embeddings |
| `stage2_steps`, `stage2_lr` | 0, 1e-5 | second stage; 0 steps turns it off |
| `stage2_max_clips`, `stage2_sources` | 2500, `{}` | second-stage data |
| `save_every` | 1000 | checkpoint interval in steps |
| `max_hours` | 0 | stop cleanly after this long; 0 means no limit |
| `seed` | 1234 | random seed |
| `smoke` | false | set by `--smoke`: a few clips and steps |

The defaults above apply when a config leaves a key out; the recipe files set their own values.

## Troubleshooting

| Problem | What to try |
| :--- | :--- |
| Out of GPU memory | `--set batch_size=8` (or lower) |
| A dataset download is refused | accept its terms on Hugging Face, then set the `HF_TOKEN` environment variable |
| The network drops during preparation | run the same command again; finished languages are cached |
| "was made with different data or languages" | use a new `name`, or delete that run's `last.pt` |
| "Only N usable clips" | check the dataset's text and audio columns, or choose another source |
| Words are skipped or garbled | check the [text advice](#writing-text-the-models-read-well), and try another `--seed` |

## Limitations

- Quality differs a lot between languages; see the benchmarks. Tonal accuracy, especially for Yorùbá, is weaker than
  character accuracy.
- Models read one language per call and do not handle mixed-language sentences reliably.
- There is no voice cloning in this repository: you choose from a model's built-in voices.
- Numbers, abbreviations and symbols are mostly not expanded for you.
- The training recipes have only been checked with very short runs.

## Project layout and development

```
murivo/      text.py       text processing per language
             model.py      the flow-matching DiT
             codec.py      VoxCPM2 AudioVAE (vendored)
             inference.py  released models and the MurivoTTS class
             data.py       download, filtering, alignment, encoding
             train.py      training, stage two, samples
             cli.py        the murivo command
configs/     the three recipes
notebooks/   generated Kaggle notebooks
scripts/     make_notebooks.py
tests/       fast checks, no GPU or downloads
```

```bash
pip install -e ".[train,dev]"
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Responsible use

Output is synthetic speech. Label it as such, and do not use it to imitate a real person or to mislead anyone.

## License, credits and citation

Code and released weights are under [Apache 2.0](LICENSE); training data keeps its own licences.
Built on [Rápido TTS](https://github.com/anurag12-webster/rapido-tts) by Anurag Kanade and
[VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB. Word alignment uses Meta's MMS. See [NOTICE](NOTICE).

To cite this project, use [CITATION.cff](CITATION.cff) (on GitHub: **Cite this repository**).
