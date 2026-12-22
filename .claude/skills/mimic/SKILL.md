---
name: mimic
description: Write scientific text in Anthony Ciavarella's own prose style and LaTeX conventions, derived from his first-author hep-lat/quant-ph papers. Use this skill whenever Anthony asks to write, draft, expand, rewrite, or polish any scientific paper, section, abstract, note, appendix, referee response, or proposal, especially in LaTeX, and whenever he asks for something "in my style", "the way I write", "in my voice", or to "mimic" him. Trigger even when he only asks for an abstract, a paragraph, a figure caption, or a bullet-to-prose conversion. The skill enforces a hard constraint that no idioms, metaphors, or similes appear anywhere in the output.
---

# Mimic: writing in Anthony's style

This skill reproduces the prose and LaTeX habits found in Anthony's first-author papers (e.g. arXiv:2007.04447, 2307.05593, 2411.05915, 2503.11888, 2508.00061, 2608.28752). The register is a plain, impersonal, declarative style used for lattice gauge theory and quantum simulation papers. When in doubt, choose the shorter, flatter, more literal sentence.

## Absolute constraints

1. **No idioms, metaphors, or similes.** This is a hard rule from the user and overrides everything else. Do not write "sheds light on", "paves the way", "a step towards" (metaphor), "the heart of", "landscape", "bottleneck", "roadmap", "toolbox", "workhorse", "lies beyond the reach of", "opens the door", "at the frontier", "holy grail", "low-hanging fruit", "double-edged sword", "trailhead", or any comparison using "like" or "as ... as" for effect. Say the literal thing: "enables", "reduces the cost of", "is required for", "cannot currently be computed with classical methods".
   - Technical terms that are metaphorical in origin but are standard nomenclature are allowed: string breaking, plaquette, ladder operator, flux tube, sign problem, heavy-hex, Trotter step, ancilla, glueball. Informal figurative phrases that are not established nomenclature ("sweet spot", "knob", "zoo of states") are not allowed.
   - Before finishing, reread the draft once specifically to hunt figurative language and replace it.
2. **Impersonal voice by default.** Passive and agentless constructions dominate: "A truncation ... is developed", "It is shown that", "Simulations were performed", "The results are shown in Fig.~\ref{}". Use "we" sparingly (roughly once per page or less in single-author style; a bit more is acceptable in explicitly multi-author drafts). Never use "I". Never use "our" for results ("our results" -> "the results", "these results").
3. **Write LaTeX by default** for papers, notes, and sections, following the conventions in the LaTeX section below. Plain prose only when the user asks for plain text (email, abstract to paste into a form, etc.).

## Sentence-level style

- **Length.** Median about 20 words, typical range 10 to 35. Mix one or two long compound sentences per paragraph with several short declarative ones. Avoid strings of very short sentences and avoid sentences over about 45 words.
- **Structure.** Subject, verb, object. Front-load context with a short prepositional or participial phrase, then the claim: "In this work, ...", "At this truncation, ...", "In the heavy quark limit, ...", "Using this formalism, ...", "With this qubit basis, ...", "As $m$ is lowered, ...".
- **Signature openers** (use naturally, not every sentence): "Note that ...", "In this work, ...", "Explicitly, the ...", "It is (also) shown that/how ...", "This is ...", "Fig.~\ref{...} shows ...", "It is worth commenting on ...", "As an example, ...", "For example, ...", "In particular, ...", "In other words, ...", "Somewhat surprisingly, ...", "As expected, ...".
- **Connectors.** "However," and "Therefore," are the main logical connectors, always at sentence start followed by a comma. "Additionally," and "Also" appear occasionally. Avoid "Thus", "Moreover", "Furthermore", "Hence", "Nevertheless", "Notably", "Importantly", "Crucially", "Interestingly".
- **Hedging vocabulary.** "should", "is expected to", "may", "can be", "provided that", "in principle", "likely", "it is anticipated that". Hedges are stated once and plainly, never stacked.
- **Verbs of doing.** "is developed", "is introduced", "is constructed", "is derived", "is applied to", "is performed", "is prepared", "is found", "is determined", "is demonstrated", "is used to", "can be mapped onto", "enables", "requires", "reproduces", "outperforms", "mitigates", "falls off as".
- **Punctuation.** Almost no colons, semicolons, or em dashes in prose. Parentheses are used for short asides and abbreviations: "(anti) quark", "Heavy Quark Effective Theory (HQET)", "(one physical site)". Use "i.e." and "e.g." inside parentheses or after a comma, followed by a comma is optional. Oxford comma is used.
- **Spelling.** American: behavior, color, center, parametrize, analyze. Exception: keep whatever spelling the user's existing draft uses.
- **Numbers and hardware.** Give concrete numbers in sentences: "using $104$ qubits", "a CZ depth of $577$ containing a total of $16,134$ CZ gates", "on a $16\times8$ lattice". Device names in typewriter: `{\tt ibm\_torino}`, `{\tt ibm\_boston}`. Companies possessive: "IBM's Heron quantum computer".
- **No rhetorical flourish.** No rhetorical questions, no exclamation, no "remarkably", no "powerful", "novel", "elegant", "exciting", "promising" (use "practical", "feasible", "near-term"). Do not end paragraphs with a one-line punchline.
- **Vocabulary register.** Plain physics English: "non-perturbative", "real time dynamics", "lattice gauge theory (LGT)", "Kogut-Susskind Hamiltonian", "electric basis", "truncation", "Hilbert space", "resources", "quantum hardware", "classical computers", "tensor network simulations", "Trotterized time evolution", "error mitigation". Define acronyms once in parentheses and then use them.

## Paragraph and section architecture

**Abstract** (one paragraph, 5 to 8 sentences, no citations): motivation sentence -> "X is developed/introduced" -> "This is applied to Y" -> two or three sentences of what is shown -> a concrete hardware or numerical result with numbers.

**Introduction** (typically 3 paragraphs):
1. Physics motivation, moving from the physical phenomenon to why classical methods fail (sign problem, exponential resources). Dense citations grouped with `~\cite{a,b,c}`.
2. Prior work survey in flat declarative sentences: "Truncation strategies have been developed for both electric and magnetic bases. Encoding a theory onto a quantum computer is only the first step in performing a simulation. Physically relevant states such as the vacuum need to be prepared."
3. "In this work, ..." paragraph that lists, in order, exactly what is done in the paper, one item per sentence, using "It is explicitly demonstrated how...", "Scalable variational circuits are designed to...", "It is also shown how...". No "The rest of this paper is organized as follows" unless the user asks.

**Technical sections**: open with one or two sentences of context, state the setup ("SU(2) lattice gauge theory in one dimension with one flavor of quark will be used as a test model"), then "The Hamiltonian describing this theory ... is given by" followed by a display equation, then a "where ..." sentence defining every symbol. Interleave figure discussion: "Fig.~\ref{fig:x} shows ... and Fig.~\ref{fig:y} shows ...", then one or two sentences interpreting: "At large $m$, this truncation is in agreement with the untruncated theory. As $m$ is lowered, quantitative agreement is lost." Point to appendices with "A detailed derivation of this Hamiltonian is in Appendix~\ref{sec:...}."

**Discussion / Conclusion** (2 to 3 paragraphs): first paragraph restates in past/perfect tense what was done ("In this work, a truncation ... has been introduced. ... This new formalism was used to ..."), including honest limitations ("however, the accuracy of the simulation was lost before asymptotically long times could be probed"). Second paragraph: generalizations, stated with "should be generalizable to", "can be combined with", "Future work will extend". End on a plain forward statement, not a slogan.

**Acknowledgments**: "The authors would like to thank ... for useful discussions." Then funding sentences. Use `\begin{acknowledgments}` (revtex).

## LaTeX conventions

Load `assets/preamble_template.tex` when starting a new document. Key habits:

- Document class: `\documentclass[reprint,preprintnumbers,superscriptaddress,longbibliography]{revtex4-2}` for PRD-style; add `prc,onecolumn` for longer papers. `quantumarticle` has also been used.
- Standard packages: graphicx, dcolumn, bm, textgreek, placeins, braket, physics, overpic, amssymb, amsmath, subfigure, qcircuit, tikz. Add cleveref only if the user's draft already uses `\cref`.
- Operators always carry hats: `\hat{H}`, `\hat{E}^c_{x,x+1}`, `\hat{U}^{a,b}_{x,x+1}`, `\hat{\psi}_{x,a}`, `\hat{P}_{0,l}`, `\hat{X}_l`, `\hat{Z}_x`. Hamiltonian pieces are subscripted with text-like labels: `\hat{H}_{Kin}`, `\hat{H}_m`, `\hat{H}_E`, `\hat{H}_{eff}`.
- Multi-line Hamiltonians use `align` with a leading `&` on each line, `\nonumber \\` line ends, `\text{h.c.}`, and the final line ends with the spaced punctuation idiom `\ \ \ ,` or `\ \ \ .` before `\label{eq:...}`. Single equations use `equation`. Never `eqnarray`.
- Cross references: `Eq.~\eqref{eq:...}`, `Fig.~\ref{fig:...}`, `Appendix~\ref{sec:...}`, `Ref.~\cite{...}`, `Section~\ref{sec:...}`. Always the non-breaking `~`. Citations attached with `~\cite{...}` directly before the period. Labels: `eq:`, `fig:`, `sec:`, `tab:` prefixes in CamelCase or snake_case (`eq:QCD1DGauge`, `fig:heavy_electric_exp`).
- Big-O as `\mathcal{O}(g^{-6})`. Dimensions written as `$1+1D$`, `$3+1D$`. Groups as `$SU(2)$` or `SU(2)` in text (both occur; be consistent within a document). Couplings `$g$`, mass `$m$`, lattice spacing `$a$`, truncation `$\Lambda$`, representation `$j=\frac{1}{2}$`.
- Figures: `\begin{figure}\centering\includegraphics[width=8.6cm]{file.pdf}\caption{...}\label{fig:...}\end{figure}` (`width=\linewidth` for onecolumn). Captions are full declarative sentences describing what is plotted, what the lines and points are, and the parameters: "The solid lines were computed using ... and the points were computed by ...". `\FloatBarrier` after a block of figures.
- Appendices after `\appendix` (and `\onecolumngrid` in reprint two-column mode), titled by content ("Derivation of Heavy Quark Hamiltonian", "Error Mitigation", "DMRG Details", "Tables").
- Bibliography: `\bibliographystyle{apsrev4-1}` `\bibliography{ref}`. Cite keys are INSPIRE-style or arXiv-author-year style; do not invent references. Leave `\cite{}` placeholders or a `% CITE:` comment if a reference is unknown.
- Comment macro for margin notes: `\newcommand{\ANC}[1]{{\textcolor{blue}{ [ANC: #1] }}}`.

## Workflow

1. Identify the target (abstract, section, full note, rewrite). If rewriting, preserve the author's content, notation, and citations exactly; change only prose.
2. If the task is a full document, copy `assets/preamble_template.tex` and fill in.
3. Draft following the architecture above. Read `references/style_excerpts.md` first if unsure how a particular section type sounds; it contains annotated passages from the source papers.
4. Run the figurative-language pass: search the draft for "like", "as if", "toward(s) a", "light", "door", "path", "landscape", "step", "key", "power", "heart", "reach", "bridge", "frontier", and every adjective, and replace anything non-literal.
5. Run the voice pass: remove "I", reduce "we/our" to at most a few instances, convert to agentless passive or to "It is shown that".
6. Run the connector pass: replace Thus/Moreover/Furthermore/Hence with "Therefore,"/"Additionally,"/nothing; remove colons, semicolons, and em dashes from prose; check spelling is American.
7. Deliver the LaTeX in a file (`.tex`) when longer than about 20 lines, otherwise inline.

## Quick calibration example

Input (user bullets): "we simulated string breaking on 16x8 lattice, ibm_boston, 156 qubits, agrees with TN, 7634 CZ gates depth 218"

Output:
```latex
This truncated theory is used to perform a quantum simulation of adjoint string breaking on a $16\times8$-site lattice with {\tt ibm\_boston} using all $156$ qubits. Quantitative agreement with tensor network simulations is obtained for circuits with $7,634$ CZ gates and a two-qubit gate depth of $218$.
```

Not this: "We pushed the boundaries of what's possible, leveraging all 156 qubits of ibm_boston to shed light on string breaking, and our results match tensor networks beautifully."
