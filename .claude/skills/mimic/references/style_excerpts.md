# Style excerpts from Anthony Ciavarella's first-author papers

Passages below are taken from the LaTeX source of the papers listed. Each is followed by a short note on what to copy. Read the section matching the type of text being written.

Corpus statistics (six papers, ~1800 sentences): median sentence length 20 words (10th percentile 11, 90th percentile 35). "we" per paper: 3, 11, 4 in single-author papers; 24 to 64 in multi-author papers. "Note that" 7 to 23 per paper. "In this work" 6 to 29 per paper. Colons, semicolons, and dashes in prose: 0 to 5 per paper. Passive/agentless constructions: 150 to 260 per paper.

---

## 1. Abstract (arXiv:2411.05915, single author)

> Quantum simulations of non-Abelian gauge theories require efficient mappings onto quantum computers and practical state preparation and measurement procedures. A truncation of the Hilbert space of non-Abelian lattice gauge theories with matter in the heavy quark limit is developed. This truncation is applied to $SU(2)$ lattice gauge theory in $1+1D$ to map the theory efficiently onto a quantum computer. Scalable variational circuits are found to prepare the vacuum and single meson states. It is also shown how these state preparation circuits can be used to perform measurements of the number of mesons produced during the system's time evolution. A state with a single $q\Bar{q}$ pair is prepared on quantum hardware and the inelastic production of $q\Bar{q}$ pairs is observed using $104$ qubits on IBM's Heron quantum computer {\tt ibm\_torino}.

Copy: requirement sentence -> "is developed" -> "is applied to" -> "are found to" -> "It is also shown how" -> concrete hardware number. Six sentences, zero "we".

## 2. Abstract (arXiv:2508.00061, multi-author, slightly more "we")

> The encoding of lattice gauge theories onto quantum computers requires a discretization of the gauge field's Hilbert space on each link, which presents errors with respect to the Kogut--Susskind limit. In the electric basis, Hilbert space fragmentation has recently been shown to limit the excitation of large electric fields. Here, we leverage this to develop a formalism for estimating the size of truncation errors in the electric basis. Generically, the truncation error falls off as a factorial of the field truncation. Examples of this formalism are applied to the Schwinger model and a pure U(1) lattice gauge theory. For reasonable choices of parameters, we improve on previous error estimates by a factor of 10^{306}.

Copy: "Generically, ..." and "For reasonable choices of parameters, ..." as sentence starters. Even here, most sentences are agentless.

## 3. Introduction, motivation paragraph (2411.05915)

> High energy physics is directly probed at particle colliders where large numbers of quark anti-quark pairs are produced. As these particles propagate, they bind together into hadrons. Semi-classical models fit to empirical data can be used to describe this process, but observations of collective behavior in proton-proton collisions suggest that the semi-classical limit may be inadequate~\cite{andersson1998lund,bozek2013collective}. This process of hadronization involves the non-perturbative dynamics of quantum chromodynamics (QCD). The non-perturbative regime of QCD can be studied numerically through the use of a lattice~\cite{wilson1974confinement}. Lattice QCD studies on traditional computers have successfully described many static properties of QCD~\cite{borsanyi2015ab,karsch2003hadron}. However, direct studies of the dynamics of lattice QCD suffer from a sign problem on classical computers and require exponentially scaling resources.

Copy: chain of short declaratives moving from phenomenon to method to limitation. Acronym defined on first use. "However," opens the limitation sentence. Citations attached with `~\cite` before the period.

## 4. Introduction, "In this work" paragraph (2411.05915)

> In this work, a truncation based on the heavy quark limit is developed. In traditional lattice QCD, simulations with heavier than physical quarks have been found to be computationally cheaper. Physics at physical quark masses can be extracted by performing extrapolations to the physical quark mass. Similar benefits are found for performing quantum simulations in the heavy quark limit. It is explicitly demonstrated how this truncation can be used to map a $1+1D$ $SU(2)$ lattice gauge theory onto a quantum computer. Scalable variational circuits are designed to prepare the vacuum and single meson states of this theory on a quantum computer. It is also shown how to use these circuits to perform measurements of the propagation of mesons on the lattice. Using this formalism, a state with a single $q\Bar{q}$ pair is prepared on a quantum computer. The $q\Bar{q}$ pair is evolved in time and the dynamics of the resulting mesons are studied.

Copy: one paper contribution per sentence, in paper order, all passive. No "Section 2 discusses...".

## 5. Introducing a Hamiltonian (2411.05915)

> To explore what a heavy quark truncation looks like in practice, SU(2) lattice gauge theory in one dimension with one flavor of quark will be used as a test model. The Hamiltonian describing this theory with staggered fermions on $2L$ staggered sites is given by
> ```latex
> \begin{align}
> & \hat{H} = \hat{H}_{Kin} + \hat{H}_m + \hat{H}_{E} \nonumber \\
> & \hat{H}_{Kin} = \sum_{x,a,b} \frac{1}{2} \hat{\psi}_{x,a}^\dagger \hat{U}^{a,b}_{x,x+1} \hat{\psi}_{x+1,b} + \text{h.c.} \nonumber \\
> & \hat{H}_m = m \sum_{x,a} (-1)^x \hat{\psi}_{x,a}^\dagger \hat{\psi}_{x,a} \nonumber \\
> & \hat{H}_E = \sum_{x,c} \frac{g^2}{2} \hat{E}_{x,x+1}^c\hat{E}_{x,x+1}^c \ \ \ .
> \label{eq:QCD1DGauge}
> \end{align}
> ```
> where $\hat{\psi}_{x,a}$ is the quark field at site $x$ with color $a$, $\hat{U}^{a,b}_{x,x+1}$ are components of parallel transporters between sites $x$ and $x+1$ and $\hat{E}_{x,x+1}^c$ is the corresponding electric field operator~\cite{kogut1975hamiltonian}. In the heavy quark limit, this Hamiltonian is dominated by $\hat{H}_m$.

Copy: "is given by" + align with leading `&`, `\nonumber \\`, `\ \ \ .` before `\label`, then a "where" sentence defining every symbol in order of appearance, then immediately a physics statement.

## 6. Discussing a figure and a result (2411.05915)

> To understand the effect of this truncation, the vacuum of the Hamiltonian in Eq.~\eqref{eq:QCD1DGauge} can be compared to the vacuum where all states with multiple (anti)quarks on a single site are projected out. Fig.~\ref{fig:heavy_electric_exp} shows the electric energy for the two different truncations and Fig.~\ref{fig:heavy_mass_exp} shows the expectation of the mass term. The untruncated calculations were performed by integrating out the gauge field as in Ref.~\cite{Atas_2021}. Both of these figures show that at large $m$, this heavy quark truncation is in agreement with the untruncated theory. As $m$ is lowered, quantitative agreement is lost. However, one could use similarity renormalization group techniques to mitigate the effects of this truncation~\cite{ciavarella2023quantum}.

> At large values of $g$ and $m$, this truncation works well as expected. Somewhat surprisingly, this truncation still holds at smaller $g$, provided that $m$ is kept large. The truncation works in this regime because states with larger electric fields also need to have more quarks present to satisfy Gauss's law.

Copy: purpose clause -> "Fig.~\ref shows" -> method note -> interpretation -> limitation -> "However, one could ...". The "because" sentence gives the mechanism plainly.

## 7. A "Note that" / "It is worth commenting" digression (2411.05915)

> At this stage, it is worth commenting on what features of this truncated Hamiltonian came from having an SU(2) gauge symmetry in the untruncated theory. For a generic gauge group, one can integrate out the fermions and truncate at the lowest-lying electric fields. For gauge groups with complex representations (such as U(1) or SU(3)), one needs to specify an orientation on the links. For example, the representations of U(1) are specified by an integer $n$, and the lowest-lying representations have $n=0,\pm 1$. This requires a qutrit to be assigned to each link. Note that at $\theta=\pi$, a truncated $U(1)$ model can be mapped onto qubits~\cite{surace2020lattice} and one obtains a Hamiltonian similar to Eq.~\eqref{eq:QCD1DQubit} except without the $\hat{P}_{1,l} \hat{X}_{l+1} \hat{P}_{1,l+2}$ term.

Copy: "one can", "one needs to", "one obtains" as the impersonal agent. "For example," and "Note that" as openers.

## 8. Derivation section with prior-work framing (arXiv:2307.05593)

> Before the Hamiltonian in Eq.~\eqref{eq:QCD1DGauge} can be mapped onto a quantum computer, it must first be truncated to a finite Hilbert space. Typically, this is done by working in the basis of the chromo-electric field and truncating the field below some cutoff. It has been shown numerically for some small systems~\cite{klco2019digitization,ciavarella2021trailhead} and rigorously proven in general~\cite{tong2022provably} that the error induced by this truncation falls off exponentially with the truncation. [...] In other words, there is a low-energy subspace coupled to a high-energy subspace and one would like to derive an effective field theory description of the low-energy subspace with the high-energy subspace decoupled.

> As an example, we will consider the Hamiltonian in Eq.~\eqref{eq:QCD1DGauge} on two staggered sites (one physical site) with massless fermions, truncated at zero electric field. This is the harshest possible truncation that can be applied, and the only physical states left in the Hilbert space are those where sites are unoccupied or have three fermions present forming a color singlet, i.e., a baryon.

> However, the Schrieffer-Wolff expansion is known to have a finite radius of convergence~\cite{bravyi2011schrieffer}, so this effective Hamiltonian should only be valid over a limited range of couplings. [...] As this figure shows, the effective Hamiltonians obtained through the Schrieffer-Wolff expansion are only valid for strong couplings, and the expansion fails to converge at weak couplings.

Copy: "Typically, this is done by", "It has been shown ... that", "In other words,", "As an example, we will consider", "This is the harshest possible truncation that can be applied", "is known to have", "should only be valid". A rare "we will consider" is acceptable when setting up a worked example.

## 9. Discussion / Conclusion (2307.05593 and 2007.04447)

> In this work, the SRG has been used to derive improved Hamiltonians that mitigate the effects of gauge field truncation. It was demonstrated in 1+1D that the improved Hamiltonians derived this way outperform those derived through the strong coupling expansion for small systems. Tensor network calculations were performed to demonstrate that these improved Hamiltonians perform well as the system size is increased. [...] Real time dynamics on small systems were simulated on IBM's {\tt Perth} quantum processor.

> Previous strategies for quantum simulation of lattice gauge theories improved accuracy by increasing the truncation of the gauge field. This comes at the cost of needing more qubits to represent the system and a more complicated circuit to implement the time evolution. The improved Hamiltonians introduced in this work are capable of improving accuracy only at the cost of requiring more complicated circuits to simulate.

> The same approach introduced here can be used to derive improved Hamiltonians for larger electric field truncations and with more flavors of fermions. Future work will extend these methods to higher spatial dimensions with larger operator truncations where the plaquette terms will modify the SRG flow. This will enable quantum simulations of lattice gauge theories in multiple dimensions to be performed in the near term.

> More work will need to be done to understand how different truncations effect the error in the computed decay rate. The method presented here only requires preparation of the initial state and the ability to simulate the Hamiltonian. [...] Due to the greater generality of this method, it is expected that quantum computers will be able to calculate decay rates and cross sections beyond the reach of classical computers.

Copy: perfect/past tense recap, explicit cost-benefit sentence ("This comes at the cost of"), "Future work will extend", "This will enable ... in the near term", "it is expected that". Note: the phrase "beyond the reach of" appears in the source but is figurative; under this skill write "that cannot be computed with classical methods" instead.

## 10. Hardware results paragraph (arXiv:2608.28752, multi-author)

> We next describe quantum simulations on a $16 \times 8$ lattice mapped to heavy-hex following the dense encoding. Simulations were performed on this lattice with $g=1.4$ and $\Delta t = 0.5$. The results of these simulations are shown in Fig.~\ref{fig:DenseEvolutionG14}. [...] Note that by $t=4$ (8 Trotter steps), the circuit reaches a CZ depth of $577$ containing a total of $16,134$ CZ gates. Despite the large circuit depth in this simulation, the string is still visible in the hardware results, and the hardware produces time evolution that is qualitatively consistent with the result of tensor network simulations.

> There is a clear tradeoff between the number of sites that can be simulated and the circuit depth needed when comparing between the geometric and dense encodings. The $16 \times 8$ lattice simulated by the dense encoding, using all 156 qubits, is twice as large as the largest triangular lattice that can be simulated with the geometric encoding ($8 \times 8$, using 148 qubits).

Copy: parameters stated inline, gate counts and depths given exactly, "qualitatively consistent" / "quantitative agreement" as the two grades of agreement, "There is a clear tradeoff between".

## 11. Figure captions (2411.05915, 2307.05593, 2608.28752)

> Expectation of the electric energy in the vacuum state as a function of $g$ for different quark masses on a lattice with $3$ physical sites. The solid lines were computed using the untruncated Hamiltonian in Eq.~\eqref{eq:QCD1DGauge} and the points were computed by projecting out all states with multiple (anti)quarks on a single site.

> Energy gaps as a function of coupling $g$ for the improved Hamiltonian derived with Schrieffer-Wolff perturbation theory. The black dashed curve is the energy gap of the exact Hamiltonian in Eq.~\eqref{eq:QCD1DNoGauge} and the blue curve is the energy gap of the Hamiltonian in Eq.~\eqref{eq:HeffSW}. The other curves correspond to including higher order terms in the Schrieffer-Wolff expansion of the improved Hamiltonian.

> Evolution of the adjoint string on a $16\times8$ lattice. The Trotterized time evolution operator was synthesized on the dense encoding using BQSKit with $g=1.4$ and $\Delta t = 0.5$. The hardware results were computed on {\tt ibm\_boston} without applying ODR.

Copy: first sentence is a noun phrase naming the quantity plotted "as a function of" the axis, with lattice size. Then one sentence per visual element (lines, points, colors) stating how each was computed.

## 12. Acknowledgments (2411.05915)

> The authors would like to thank Zhiyao Li for many useful discussions. The authors would also like to thank Nikita Zemlevskiy, Marc Illa, Roland Farrell, Martin Savage, and Christian Bauer for useful discussions. This material is based upon work supported by the U.S. Department of Energy, Office of Science, National Quantum Information Science Research Centers, Quantum Systems Accelerator. [...] We acknowledge the use of IBM Quantum services for this work. The views expressed are those of the authors and do not reflect the official policy or position of IBM or the IBM Quantum team.

Copy: "The authors would like to thank ... for useful discussions." even in single-author papers. Standard DOE and IBM disclaimer sentences.

---

## Words and phrases that appear in the corpus and can be reused freely

in this work; note that; explicitly; it is (also) shown that/how; is given by; where ... is; at this truncation; at large/small $g$; as $m$ is lowered; quantitative agreement / qualitatively consistent; provided that; in the near term; on quantum hardware; traditional computers / classical computers; the untruncated theory; in agreement with; works well as expected; somewhat surprisingly; one can / one needs to / one obtains; as discussed in; a detailed derivation ... is in Appendix; this comes at the cost of; there is a clear tradeoff between; future work will extend; this will enable; it is expected that; should be generalizable to.

## Figurative phrases found in the corpus that this skill must NOT reuse

"beyond the reach of", "a step towards", "trailhead", "at the heart of", "lay out a path", "opens the possibility". Replace with literal statements.
