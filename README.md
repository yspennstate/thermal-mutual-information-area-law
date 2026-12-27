# Sharp exponents for the thermal area law with power-law interactions, without clustering

[Paper (PDF)](main.pdf)

Yitzchak Shmalo

Zenodo: https://doi.org/10.5281/zenodo.25651492

We study the mutual information between the two halves of a finite quantum spin system on {1,...,L}^d in thermal equilibrium, when the pair interactions are bounded by J dist(x,y)^(-alpha). No spectral gap, clustering, symmetry or sign condition is assumed. We prove that in dimensions d = 1, 2, 3 the area law I = O(L^(d-1)) holds for every such system if alpha > 2, 5/2, 3 respectively, and that at and below these exponents it fails for suitable systems, with one fixed large coupling strength. At the threshold the worst case is of order L^(d-1) log L. In d = 2 and 2 <= alpha < 5/2 the worst case is of order L^((8-2 alpha)/3). If the interaction norms meeting each site are also uniformly bounded, the threshold is min{(d+3)/2, 3} in every dimension. The upper bounds come from a sequence of weak measurements, one dyadic length scale at a time, which records a small number of collective variables across the cut.

## Contents

- `main.pdf`: the paper.
- `main.tex` and `sec_*.tex`: its source. Run the figure script first, then `pdflatex main` three times.
- `code/make_figures.py`: draws every figure into `figures/` and computes the numbers in them (`python code/make_figures.py`; needs numpy, scipy and matplotlib).
- `CREDITS.md`: the earlier work the paper rests on.

The paper's last section states which AI systems were used and how.
