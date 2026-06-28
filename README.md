# ILC_ML

Machine-learning and ILC analysis code for CMB/dust-filament simulations.

This repository tracks **scripts, documentation, and small text files only**. Large data products (`.npy`, `.fits`, model checkpoints, plots, etc.) are excluded via `.gitignore` and should stay on scratch storage or be shared separately.

## What is tracked

- Python scripts (`.py`), shell/Slurm scripts (`.sh`, `.slurm`)
- Documentation (`.md`, `.txt`, LaTeX `.tex`/`.bib`)
- Small config files (`.yaml`, `.json`, `requirements.txt`, etc.)

Notebooks (`.ipynb`) are excluded by default because they often embed large plot/output data. To include them, clear outputs first:

```bash
pip install nbstripout
find . -name "*.ipynb" -exec nbstripout {} \;
# then temporarily remove `*.ipynb` from .gitignore, or force-add one file
```

## What is excluded

- Array/map data: `.npy`, `.npz`, `.fits`, `.h5`, …
- Model weights: `.pt`, `.pth`, `.ckpt`
- Plots and figures: `.png`, `.pdf`, …
- Slurm output logs, `__pycache__`, vendored `_pydeps/`

## Nested Git repositories

These subdirectories already have their own `.git` history. If you `git add` them from this repo, Git will record a **gitlink** (submodule pointer), not the file contents:

- `DustFilaments/`
- `toy_model/toy_model/DustFilaments/new_patches/`
- `toy_model/toy_model/DustFilaments/new_patches/new_patches/Interscale-CMB-Reconstruction-Code/`
- `toy_model/toy_model/DustFilaments/new_patches/new_patches/ICML2026/`
- `toy_model/toy_model/DustFilaments/new_patches/new_patches/ICML2026/code_release/`
- `toy_model/toy_model/DustFilaments/new_patches/new_patches/multifreq-interscale-paper/`
- `toy_model/toy_model/DustFilaments/new_patches/new_patches/NeurIPS-2026-CMB/`

To include those files in **this** repo instead, remove each nested `.git` directory (after backing up or pushing those repos elsewhere), then re-add the paths.

## Quick start

```bash
cd /scratch/gpfs/JDUNKLEY/hshao/ILC_ML
git status          # see what would be tracked
git add .
git commit -m "Initial commit: scripts and documentation"
```

## Large text files

A few `.txt`/`.md` files exceed 1 MB (training logs, summaries). Review with:

```bash
find . -type f \( -name "*.txt" -o -name "*.md" \) -size +1M ! -path "*/.git/*"
```

Add specific paths to `.gitignore` if you do not want them in the remote.
