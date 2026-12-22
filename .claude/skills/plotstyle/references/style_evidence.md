# Evidence for the plotstyle rules

Source: arXiv source tarballs of Anthony's first-author papers listed on INSPIRE (author 1991920). Measured on 2026-11-02 with PyMuPDF from the figure PDFs (`page.get_fonts`, `get_text('dict')`, `get_drawings`).

## Corpus and tooling by era

| Paper | Year | Tool used for figures | Weight |
|---|---|---|---|
| 2608.28752 (2D adjoint string breaking) | 2026 | matplotlib 3.7.1 (Anthony), 3.10/3.11 (co-author panels) | high |
| 2508.00061 (truncation uncertainties) | 2025 | matplotlib 3.10 + usetex Latin Modern, inward ticks | low (probably co-author made) |
| 2503.11888 (efficient SU(3) truncations) | 2025 | matplotlib 3.3.2 | high |
| 2502.03533 (Hilbert space fragmentation) | 2025 | matplotlib 3.3.2 | high |
| 2411.05915 (string breaking, heavy quark limit) | 2024 | matplotlib 3.3.2 | high (single author) |
| 2411.16704, 2402.10265, 2307.05593, 2211.07684, 2210.04965, 2207.09438, 2112.09083, 2101.10227 | 2021–2024 | Wolfram Mathematica | style context only |
| 2203.11988, 2007.04447 | 2020–22 | no data figures | none |

Anthony's local anaconda install has matplotlib 3.7.1, the same version that produced the main 2608.28752 figures.

## Measurements (matplotlib 3.3.2 / 3.7.1 figures)

- **Page size:** 6.0 x 4.0 in in 22 figures. Two-panel rows are 12 x 5 or 14 x 5. Single figures are 7 x 5 (2608). Narrow heatmaps are 3.1 x 4.05 (tight bbox of a 3 x 4 canvas).
- **Inclusion:** `width=8.6cm` (revtex reprint two-column, 2411.05915, 2502.03533) or `0.5\linewidth` / `\linewidth` (one-column prc, 2503.11888, 2608.28752).
- **Fonts:** DejaVuSans / DejaVuSans-Oblique (mathtext dejavusans) only. No Computer Modern, so no usetex.
- **Text sizes:** tick labels and legends 10.0 pt, axis labels 18.0 pt, subplot titles 16 pt, crowded legends 7–8 pt.
- **Line colors (count):** darkcyan 18, purple 15, darkgreen 10, black 10, blue 8, darkorange 6, green 5.
- **Marker fills:** darkcyan, darkgreen, purple, lightsteelblue (scatter), black, blue, darkorange, green.
- **Line widths:** 1.5 pt (69 paths), 1.0 pt (22), 0.8 pt (axes spines/ticks). These are matplotlib defaults.
- **Marker size:** 6 pt (the default) for most markers, 3–4.5 pt for dense scatter.
- **Ticks:** outward, bottom/left only, no minor ticks. No grid. Default framed legend.
- **Heatmaps:** `rainbow` colormap, colorbar on the right, t increasing downward, x horizontal.
- **Icons:** raster images at about 0.6 in tall on 6 x 4 canvases, placed at the top of the axes. The "Q" crystal icon marks hardware data and the "C" chip icon marks classical simulation. The same icons appear in the Mathematica-era figures (`*_icon.pdf`, `*_logo.pdf` in 2307.05593 and 2402.10265). They were extracted from `meson_number_ibm_L12.pdf` and `prob_plot.pdf` into `assets/`.

## Typical plot types
1. Hardware vs. classical time evolution: purple line ("Classical") with darkcyan diamond markers and error bars ("ibm_torino"), plus a Q icon.
2. Truncation vs. exact over a coupling scan: solid lines for exact and same-colored markers (D, o, ^, s) for the truncation, one color per parameter value.
3. Space-time heatmaps of local probabilities (rainbow), stacked classical/hardware, with C/Q icons.
4. Convergence in bond dimension or volume L: darkcyan line with circle markers, fits in purple/green, effective values as black dots.
5. Two-panel rows for comparing lattice sizes or observables.

## Mathematica era (2021–2024), for context
The same palette carried over: darkcyan/teal and purple for the main pair, black for exact, and the same C/Q icons. Fonts were Arial at 6.5 pt ticks and about 9.4 pt labels on 3.6 x 2.4 in canvases. That size ratio is close to the 10/18 pt on 6 x 4 in used in the matplotlib figures.

## Verification
`examples/original_vs_skill.png` shows three originals from 2411.05915 (left) next to versions made with synthetic data by `anthony_style.py` (right). Fonts, sizes, colors, markers, legend, and icon placement agree.
