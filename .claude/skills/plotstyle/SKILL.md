---
name: plotstyle
description: Make matplotlib figures in Anthony Ciavarella's own plotting style, derived from the figure files of his first-author hep-lat/quant-ph papers (arXiv:2411.05915, 2502.03533, 2503.11888, 2608.28752). Use this skill whenever Anthony asks for a plot, figure, graph, chart, or matplotlib code for a paper, talk, note, or quick look, including "plot this", "make a figure", "in my style", "my usual style", or when converting data, a notebook, or a Mathematica plot into a matplotlib figure. Covers figure size, fonts, colors, markers, hardware-vs-classical comparisons, space-time heatmaps, and the optional C/Q (classical/quantum) icons, which are added only on explicit request.
---

# plotstyle: Anthony's matplotlib figures

The style was measured from the vector PDFs in the arXiv sources of his first-author papers. It is plain matplotlib with a few fixed choices. Do not "improve" it with seaborn themes, grids, LaTeX fonts, inward ticks, or despined axes. Those do not appear in his figures.

## Quick start

```python
import sys; sys.path.insert(0, r"C:\Users\Work\.claude\skills\plotstyle\assets")
import matplotlib.pyplot as plt
import anthony_style as aps
aps.use_style()                         # loads assets/anthony.mplstyle

fig, ax = plt.subplots(figsize=aps.figsize(1))      # (6, 4)
ax.plot(x, y)                                       # darkcyan by default
ax.set_xlabel("t"); ax.set_ylabel(r"$\langle \hat{O} \rangle$")
aps.save(fig, "observable.pdf")
```

Always load the style through `aps.use_style()`. If the code has to stand alone (e.g., for a collaborator), inline the rcParams from `assets/anthony.mplstyle` (and, if icons were requested, copy the icon PNGs next to the script).

## Rules

**Canvas and export**
- Single figure: `figsize=(6, 4)`. The LaTeX include is `\includegraphics[width=8.6cm]{...}` in two-column revtex (or `width=0.5\linewidth` in one-column `prc` revtex).
- Two panels side by side: `plt.subplots(1, 2, figsize=(12, 5))` (or `(14, 5)`), included at `width=\linewidth`. Each panel keeps its own y label. Short panel titles at 16 pt (e.g. `"$4\times 4$"`) are used when the panels differ by lattice size.
- Narrow single heatmap: about `(3, 4)`. Two stacked heatmaps (exact above hardware): about `(5, 3.6)` with `plt.subplots(2, 1, sharex=True)` and one shared colorbar.
- Always save vector PDF with `bbox_inches="tight"`. Use a descriptive snake_case filename that includes the parameters, e.g. `meson_number_ibm_L104.pdf`, `string_evolution_16x8_g14.pdf`, `break_oscillate_probs_8x8_g11.pdf`.

**Text**
- Use matplotlib's default font (DejaVu Sans) with default mathtext. **Never `usetex`.**
- Axis labels are 18 pt (`axes.labelsize`). Tick labels and legends stay at the default 10 pt. Shrink the legend to 8 pt if it is crowded.
- Labels are short: a bare symbol for the variable (`t`, `x`, `g`, `m`, `L`, `p`), and for the observable either mathtext (`r"$H_E/(2L)$"`, `r"$am_G$"`, `r"$\theta_1$"`, `r"$\sum_x \hat{P}_{0,x}\hat{P}_{1,x+1}$"`) or a short plain-English phrase (`"Probability"`, `"Vacuum Overlap"`, `"Bond Dimension"`, `"Distance"`). No units and no brackets around units, since the quantities are lattice units. In older figures `<O>` was written with plain angle brackets. Prefer `r"$\langle \hat{O} \rangle$"`.
- No suptitle and no title on single-panel figures. The caption carries that information.

**Color**
- The cycle uses named CSS colors in this order: `darkcyan`, `purple`, `darkorange`, `green`, `blue`, `black`.
- A single series is `darkcyan`. A pair is `darkcyan` + `purple`.
- An exact or classical reference curve is `purple` (or `black` when it is a set of exact points). Hardware data is `darkcyan`. In multi-dataset hardware figures (2608.28752), string breaking is `blue` and string oscillation is `darkgreen`.
- For a family of parameter values (several `g` or `m`), give each value one color and use the same color for its exact line and its truncated or approximate markers.
- Heatmaps use `cmap="rainbow"` with `vmin=0, vmax=1` for probabilities. Density scatter and contour maps occasionally use `viridis`/`inferno`. Do not introduce other palettes.

**Lines, markers, error bars**
- Defaults: 1.5 pt lines, 6 pt markers, solid lines.
- Exact or continuum result: solid line. Approximation or truncation: markers only (`ls="none"`) in the same color. Marker order: `o`, `^`, `D`, `s` (`aps.MARKERS`).
- Hardware data: `ax.errorbar(..., marker="D", ls="none")` with no caps (`capsize=0`), plotted over a solid classical line. Label the series with the device name in plain text (`"ibm_torino"`, `"ibm_boston"`) or as `"... (Hardware)"`. Label the reference `"Classical"` or `"... (MPS)"`.
- Simulated curves sampled at a few discrete times use markers joined by a dashed line (`marker="o", ls="--"`).
- Convergence plots (bond dimension, system size `L`) use a line with circle markers (`marker="o"`) in darkcyan.

**Axes and legend**
- Use the matplotlib default axes: four spines, outward ticks on bottom/left only, no minor ticks, no grid.
- Use a framed default legend at `loc="best"`. Legend entries are compact (`"g=1.5"`, `"m=0.5"`, `"(1,2,1)"`).
- Use a log scale only where the quantity spans decades (truncation errors, correlators). Otherwise plot `log(|Correlator|)` directly as the y value, as in 2503.11888.
- Use vertical dashed grey lines (`ax.axvline(g0, color="grey", ls="--", lw=0.8)`) with a small text label to mark the coupling values used elsewhere in the paper.

**C/Q icons: only when Anthony explicitly asks for them**
- **Default: no icons.** Do not add an icon unless Anthony explicitly asks for one in the current request (e.g. "add the Q icon", "with the classical/quantum icons"). Do not add them on your own because the data comes from hardware or a simulation, and do not suggest adding them.
- When asked: use `aps.add_icon(ax, "quantum")` (crystal with a "Q") for quantum-hardware data and `aps.add_icon(ax, "classical")` (chip with a "C") for classical simulation (MPS, exact diagonalization, tensor networks).
- Placement: top of the axes, to the left of a legend in the upper right (`loc="upper center"`), or in the upper-right corner when the legend is elsewhere. On heatmaps, put it across the top-right corner (`loc="corner", size=0.13`).

## Recipes

**Hardware vs. classical time evolution** (2411.05915, meson_number_ibm):
```python
fig, ax = plt.subplots(figsize=aps.figsize(1))
aps.hardware_vs_classical(ax, t_exact, y_exact, t_hw, y_hw, hw_err=err, hw_label="ibm_torino")
ax.set_xlabel("t"); ax.set_ylabel(r"$\sum_x \hat{P}_{0,x}\hat{P}_{1,x+1}$")
```

**Truncation or approximation vs. exact for several couplings** (heavy_trunc_el):
```python
for (c, mk), g in zip(aps.style_cycle(len(gs)), gs):
    ax.plot(m, exact[g], color=c)
    ax.plot(m, approx[g], color=c, marker=mk, ls="none", label=f"g={g}")
ax.legend()
```

**Space-time evolution of a local observable** (string1_P1Ev, quark_evolution_ibm):
```python
fig, ax = plt.subplots(figsize=(3, 4))
aps.spacetime_heatmap(ax, P[t, x])     # x horizontal, t downward, rainbow, colorbar right
```
For classical vs. hardware, stack two heatmaps (`plt.subplots(2, 1, sharex=True)`) and one colorbar (C icon on top, Q icon on bottom only if Anthony asks for icons).

**Two-panel comparison** (break_oscillate_probs_8x8_g14):
`plt.subplots(1, 2, figsize=(12, 5))`. Put the full time window on the left and a second observable or a zoom on the right.

## Checklist before returning a figure
1. Was `aps.use_style()` called (or the rcParams inlined)? Is usetex off?
2. Is the size `(6, 4)` for single figures or `(12, 5)`/`(14, 5)` for rows?
3. Do the colors come from darkcyan/purple/darkorange/green/blue/black, with exact as a line and approximate or hardware as markers?
4. No C/Q icons unless Anthony explicitly asked for them in this request.
5. Is the output a PDF with a tight bbox and a descriptive filename?

See `references/style_evidence.md` for the measurements behind each rule and `references/examples/` for thumbnails of the original figures.
