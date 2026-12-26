# Sharp exponents for the thermal area law with power-law interactions, without clustering

Author: Yitzchak Shmalo. The mathematics was drafted and checked with AI systems, as stated in the paper's declaration.

## Prior work the paper rests on

- M. M. Wolf, F. Verstraete, M. B. Hastings, J. I. Cirac, Area laws in quantum systems: mutual information and correlations, Phys. Rev. Lett. 100 (2008) 070502. The variational argument for the mutual information.
- D. Kim, T. Kuwahara, K. Saito, Thermal area law in long-range interacting systems, Phys. Rev. Lett. 134 (2025) 020402. The area law under a clustering assumption.
- C. M. Fortuin, P. W. Kasteleyn, Physica 57 (1972) 536-564, and G. Grimmett, The Random-Cluster Model, Springer 2006. The representation used to order small blocks of spins.
- H. Duminil-Copin, C. Garban, V. Tassion, Long-range models in 1D revisited, Ann. Inst. Henri Poincare Probab. Stat. 60 (2024). The renormalization inequality used on the line (Lemma 2 of the arXiv version).
- J. Eisert, M. Cramer, M. B. Plenio, Area laws for the entanglement entropy, Rev. Mod. Phys. 82 (2010) 277-306. Survey.
- T. Kuwahara, K. Saito, Area law of non-critical ground states in 1D long-range interacting systems, Nat. Commun. 11 (2020) 4478.

## What is in this folder

- `main.tex`, `sec_*.tex`: the source.
- `code/make_figures.py`: every figure and every number plotted, with a fixed random seed.
- `figures/`: the figures the script writes.

Build: run `python code/make_figures.py`, then `pdflatex main.tex` three times.
