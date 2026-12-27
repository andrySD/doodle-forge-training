# Contributing to Doodle Forge Training

Thanks for your interest in improving the Doodle Forge training pipeline. This guide explains how to set up, validate, and submit changes.

## Before You Start

- Read the main [README](README.md) for the pipeline architecture, runtime profiles, and export workflow.
- Search [existing issues](https://github.com/andrySD/doodle-forge-training/issues) before opening a new one.
- Report bugs and request features using the issue templates in `.github/ISSUE_TEMPLATE/`.
- Flutter app issues (canvas preprocessing, on-device classifier, UI) belong in the [doodle-forge](https://github.com/andrySD/doodle-forge) repository unless they require a change to training or export here.
- Never post secrets, credentials, local absolute paths, checkpoints, downloaded datasets, or raw notebook outputs in issues or pull requests.

## Development Setup

Requires Python 3, Git, and a Jupyter-compatible environment (Google Colab, Kaggle, or local Jupyter) for the notebook.

```bash
git clone https://github.com/andrySD/doodle-forge-training.git
cd doodle-forge-training

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Strip notebook outputs on commit (recommended once per clone):
nbstripout --install --attributes .gitattributes
```

Notes:

- The notebook also installs its own runtime dependencies in its first cell (`tensorflow numpy scikit-learn matplotlib Pillow tqdm certifi`). `tqdm` is not listed in `requirements.txt` today; install it locally if you do not run the notebook bootstrap cell.
- Kaggle runs need **Accelerator = GPU** and **Internet = ON**.
- A GPU is recommended for full training (50,000 samples/class, up to 60 epochs). Use the smoke profile first.

## Validating Changes

There is currently no automated test suite or CI workflow in this repository. Contributors must validate locally and describe the evidence in the pull request:

1. If you touched the notebook, run a smoke pass with `SMOKE_TEST = True` and confirm:
   - runtime and paths are detected correctly;
   - the class-diversity audit reports 25/25 classes and passes per-batch checks;
   - `val_accuracy` rises across smoke epochs and clean train/validation accuracy stay close;
   - metrics and plots are produced under the runtime output directory.
2. If you touched export or model definitions, run `python export_tflite_from_checkpoint.py` (or the notebook export cell) and confirm:
   - labels count is exactly 25;
   - TFLite input/output shapes are `[1, 64, 64, 1]` and `[1, 25]`;
   - Keras/TFLite argmax agreement is at least 0.99;
   - model size is at or below the 200 MB budget.
3. Do not commit generated outputs: `.venv/`, `local_run/`, `output/`, `data/`, checkpoints, datasets, notebook outputs, or `.env`. `nbstripout` should strip cell outputs automatically.
4. If you change `IMG_SIZE`, `SEED`, `MARGIN`, augmentation, or the model architecture, document the compatibility impact (Flutter preprocessing, checkpoint resume, TFRecord cache keys, and `export_tflite_from_checkpoint.py` must stay in sync with the notebook).

> Known current limitation: the notebook's calibration cell passes an unsupported `size=64` keyword to `collect_predictions`. If your work touches that cell, fixing or working around it is welcome; document it clearly in the PR. See the README's Known Limitations section.

## Issue and Pull Request Flow

1. Open an issue (bug report or feature request template) describing the problem, scope, and evidence. For small documentation fixes, an issue is still recommended but not mandatory.
2. Fork the repository or create a branch from `main` using a descriptive name. The repository has used prefixes such as `feat/`, `fix/`, `docs/`, `chore/`; prefer lowercase, hyphenated descriptions (for example `docs/refresh-readme`, `fix/calibration-call`).
3. Make focused commits. Use [Conventional Commits](https://www.conventionalcommits.org/) with an optional scope:
   - `feat(colab): ...`
   - `fix(export): ...`
   - `docs(readme): ...`
   - `chore(git): ...`
   - `test(...)`, `refactor(...)`, `perf(...)` as appropriate.
4. Do not add `Co-Authored-By` or AI-attribution trailers.
5. Push your branch and open a pull request. In the body include:
   - `Closes #<issue>` or `Fixes #<issue>` when applicable;
   - a short summary of what changed and why;
   - files changed and the design/behavior impact;
   - validation evidence (smoke run results, export check output, or explicit reason if a run was not possible);
   - any known limitations or follow-ups.
6. Keep pull requests scoped. If a change spans independent concerns (for example model architecture plus export tooling plus docs), consider separate PRs or explain the dependency clearly.

## Style and Conventions

- Generated artifacts (code, comments, docs, issue/PR text) default to English unless maintainers request otherwise.
- Keep the label order in `labels_25.txt` stable; it is part of the contract with the Flutter app. Any label change requires coordinated app updates and documentation.
- Keep the training preprocessing contract aligned with the Flutter app: 64×64 input, bounding-box fit with margin, Bresenham line drawing, polarity `bg=0 / stroke=1`.
- Prefer deterministic behavior where practical (seeds, hash-based splits, cache naming/versioning). If a change affects caching or resume, update the cache/pipeline versioning and document migration.
- Preserve notebook cleanliness: no committed outputs, no local absolute paths, no secrets.
- Python code should remain compatible with the dependency range in `requirements.txt` or the PR should explicitly state and justify a dependency change.

## Security

Do not open a public issue for a suspected security problem or accidental secret exposure. Contact the repository owner (`andrySD`) privately through GitHub instead.

## License

By contributing, you agree that your contributions are licensed under the repository's [MIT License](LICENSE). The training data is the [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google under CC BY 4.0; keep dataset attribution intact in docs and distributions.
