# Contributing

Issues and pull requests are welcome, especially listening feedback from native speakers, new data
sources and fixes to text processing.

```bash
pip install -e ".[train,dev]"
ruff check .
pytest -q
```

- The frontends used by released checkpoints (`SingleLanguageFrontend`, `OctaFrontend`, `EnglishFrontend`,
  `PanAfricanFrontend`) must keep producing the same output, or those models change how they sound.
- Notebooks are generated: edit `murivo/`, `configs/` or `scripts/make_notebooks.py`, then run that script.
- State what you actually ran. Do not report quality numbers without the command that produced them.
