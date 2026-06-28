# Matplotlib style guide (CONGRESS + FRESCO catalog paper)

A self-contained writeup of the matplotlib configuration used across the
CONGRESS + FRESCO + JADES emission-line catalog paper. Designed to be
shareable: drop the snippet below into your own scripts and your plots
will inherit the look.

## TL;DR — drop-in style module

Save the file below as `plot_style.py` somewhere on your `PYTHONPATH`
(or in the same dir as your scripts), then start every figure script
with:

```python
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import use_paper_style
use_paper_style()
```

The function is idempotent and only touches `plt.rcParams`. No global
state to worry about.

```python
# plot_style.py — share this file freely.
"""Shared matplotlib style.

- serif font, fontsize ~14 (axis labels), 13 (ticks), 11 (legend)
- ticks pointing inward on all four sides + minor ticks on
- no grid anywhere
- clean blue / orange / grey colour cycle
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe


# ----------------------------------------------------------------------
# Palette — used both for the rcParams prop-cycle and any anonymous
# plot calls that just want a "nice colour". Slightly desaturated
# relative to default matplotlib so neighbours don't fight on the page.
# ----------------------------------------------------------------------
PALETTE = {
    "blue":    "#2E5C8A",
    "orange":  "#E08214",
    "grey":    "#7A7A7A",
    "lblue":   "#7FA8C9",
    "lorange": "#F2B66D",
    "dark":    "#222222",
    "green":   "#2E8B57",
    "purple":  "#7A4B8A",
}


# ----------------------------------------------------------------------
# Path-effects: add a white halo under dark text on busy backgrounds,
# or a black halo under bright text on dark backgrounds. Use as:
#     ax.text(..., path_effects=PE_DARK)
# ----------------------------------------------------------------------
PE_DARK  = [pe.withStroke(linewidth=2.5, foreground="w")]
PE_LIGHT = [pe.withStroke(linewidth=2.5, foreground="k")]


def use_paper_style():
    """Apply the rcParams. Call once at the top of each figure script."""
    rc = {
        # fonts
        "font.family":       "serif",
        "font.serif":        ["DejaVu Serif", "Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset":  "stix",
        "font.size":         14,
        "axes.labelsize":    14,
        "axes.titlesize":    14,
        "xtick.labelsize":   13,
        "ytick.labelsize":   13,
        "legend.fontsize":   11,

        # figure
        "figure.dpi":   120,    # on-screen preview
        "savefig.dpi":  200,    # saved files
        "savefig.bbox": "tight",

        # axes
        "axes.linewidth":  1.0,
        "axes.edgecolor":  "#222222",
        "axes.labelcolor": "#222222",
        "axes.grid":       False,           # no grid, ever
        "axes.prop_cycle": mpl.cycler(color=[
            PALETTE["blue"], PALETTE["orange"], PALETTE["grey"],
            PALETTE["green"], PALETTE["purple"], PALETTE["lblue"],
        ]),

        # ticks — inward on all four sides + minor ticks always visible
        "xtick.direction":      "in",
        "ytick.direction":      "in",
        "xtick.top":            True,
        "ytick.right":          True,
        "xtick.minor.visible":  True,
        "ytick.minor.visible":  True,
        "xtick.major.size":     5.0,
        "ytick.major.size":     5.0,
        "xtick.minor.size":     2.8,
        "ytick.minor.size":     2.8,
        "xtick.major.width":    1.0,
        "ytick.major.width":    1.0,
        "xtick.minor.width":    0.8,
        "ytick.minor.width":    0.8,

        # legend / lines / markers
        "legend.frameon":   False,
        "lines.linewidth":  1.6,
        "lines.markersize": 4.5,
    }
    plt.rcParams.update(rc)
```

That's the whole thing. Everything below is the project-specific
conventions layered on top.

## Conventions

### Survey colour palette

When a figure draws CONGRESS (F356W) **and** FRESCO (F444W) on the
same axes, we use a fixed survey palette so the eye can recognise
them across the paper:

| Survey            | Colour                | Hex          | Source             |
|-------------------|-----------------------|--------------|--------------------|
| CONGRESS / F356W  | vibrant orange        | `#F97316`    | Tailwind orange-500 |
| FRESCO   / F444W  | cobalt blue           | `#3B82F6`    | Tailwind blue-500   |
| JADES             | dimgrey               | `dimgrey`    | matplotlib named    |

The orange–blue pair is high-contrast in lightness, so it remains
distinguishable in greyscale and is safe for protanopia/deuteranopia.
Tailwind 500-series colours are well-saturated without being lurid.

Two minor variants for CONGRESS-internal distinctions (used only in
the exposure schematic of Fig 1):

- `#C2410C` (Tailwind orange-700) — module A
- `#FDBA74` (Tailwind orange-300) — module B

### NIRCam vs NIRSpec contrast palette

When the figure's discriminator is "NIRCam grism" vs "JADES NIRSpec"
(only used in Figs 4, 5, 19 of this paper), switch to:

| Population         | Colour     | Hex         |
|--------------------|------------|-------------|
| NIRCam grism       | purple     | `#9467BD`   | Tableau 10 |
| NIRSpec MOS        | green      | `#2CA02C`   | Tableau 10 |
| NIRCam+NIRSpec overlap | dim cool grey | `#5F6062` |
| Ground-only spec-z | silver     | `silver`    | matplotlib named |

Purple + green are complementary in additive light, so the overlap
mixes to a near-neutral grey — useful when stacking populations.

### Z-order

When both surveys appear on the same axes, CONGRESS goes on top:

```
ZORDER_FRESCO   = 10
ZORDER_CONGRESS = 20   # ≡ FRESCO + 10
ZORDER_JADES    = 5    # footprints sit below both
```

### Filter convention via marker shape

When a single panel carries the same line measured in two grisms,
distinguish them by marker shape rather than colour:

- F356W → circle (`marker="o"`)
- F444W → square (`marker="s"`)

This frees up colour to encode the line identity.

### Line-identity palette (for multi-line panels)

For the rest-frame emission-line panels (SFRD, LF):

| Line       | Hex       | Notes |
|------------|-----------|-------|
| Pa α       | `#1f77b4` | tab:blue |
| Pa β       | `#17becf` | tab:cyan/teal — chosen explicitly to avoid green↔red clash next to HeI |
| He I 1.083 µm | `#d62728` | tab:red |
| Hβ         | `#9467bd` | tab:purple |
| Br β       | `#ff7f0e` | tab:orange |
| Hα (Lin+25)| `#e377c2` | tab:pink |

These are matplotlib's `tab:` defaults; the only deliberate
deviation is Pa β → teal (the default `tab:green` collides visually
with HeI red for colour-blind viewers).

### Marker conventions (SFRD-style figures)

For mixed-data figures combining this work and literature:

| Marker class              | `ms` | `mew` | `capsize` |
|---------------------------|-----:|------:|----------:|
| This-work science points  |  18  | 2.0   | 4         |
| External companion data   |  8.5 | —     | 2.5       |
| Literature compilation    |  7.0 | —     | 2.5       |
| Legend marker proxies     |  11  | —     | —         |

Error bars get `lw=2.2` for the headline points and `lw=1.0` for
literature compilations; markers have black edges (`mec="k"`) so they
stand out over dense background contours.

### Text path effects

Annotated text on busy backgrounds always wears a halo:

```python
from matplotlib import patheffects as pe
PE_DARK  = [pe.withStroke(linewidth=2.5, foreground="w")]
PE_LIGHT = [pe.withStroke(linewidth=2.5, foreground="k")]

ax.text(x, y, "label", color="black", path_effects=PE_DARK)
```

Use `PE_DARK` for dark text on dark/bright/busy backgrounds, and
`PE_LIGHT` for bright text (e.g. annotations on top of inferno or
viridis images).

### What we deliberately do NOT do

- **No grids** anywhere in the paper (`axes.grid = False` in rcParams,
  plus no explicit `ax.grid()` calls). Grids fight with the data and
  the inward minor ticks already give the eye enough cue.
- **No frames on legends** (`legend.frameon = False`). Legends sit
  on whitespace whenever possible.
- **No bbox on annotation text** unless absolutely necessary —
  prefer `path_effects` with a white stroke instead.
- **No default sans-serif font**. Everything is serif so equations
  and labels typeset consistently with the journal body text.

## Minimal worked example

```python
import sys, os, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import use_paper_style, PALETTE, PE_DARK
use_paper_style()

x = np.linspace(0, 10, 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, np.sin(x),     lw=1.8, color=PALETTE["blue"],   label="sin")
ax.plot(x, np.cos(x),     lw=1.8, color=PALETTE["orange"], label="cos")
ax.set(xlabel="x", ylabel="f(x)", xlim=(0, 10), ylim=(-1.2, 1.2))
ax.text(2.0, 0.9, "demo", color="black", path_effects=PE_DARK)
ax.legend(loc="lower left")
fig.savefig("demo.pdf")
```

The result will inherit the serif font, inward ticks on all four
sides, no grid, no legend frame, and the project palette — i.e. the
look of the CONGRESS+FRESCO paper figures.

## Why this set of choices

- **Serif + STIX math** so the figures match the journal body text
  (ApJ uses Computer Modern / similar serif). Embedded math (`$x$`,
  `$\alpha$`, etc.) renders consistently.
- **Inward ticks on all four sides** + visible minor ticks: classical
  astronomy-paper look. Outward ticks waste real estate at small
  figure sizes; minor ticks give the eye a calibration anchor without
  needing a grid.
- **Slightly muted palette** (PALETTE blues/oranges rather than
  matplotlib's default tab10) keeps neighbouring traces from
  competing for attention at typical paper-figure resolution.
- **dpi 200 for savefig** so PDFs are crisp at typical journal print
  resolution; bbox=tight removes whitespace around the figure (no
  manual cropping needed).

## Adapting to your own project

The structure above is intentionally modular — feel free to mix &
match:

1. **Just the rcParams** (font, ticks, grid, legend) — the universal
   piece. Drop in `use_paper_style()` and you're done.
2. **+ Palette + path-effects** for figures that need a fixed colour
   convention or text overlays.
3. **+ Marker / line conventions** for science panels with multiple
   surveys, filters, or lines.

If you're sharing a figure between papers, the rcParams keep the
look consistent without locking in your colour choices — those live
in your own script.
