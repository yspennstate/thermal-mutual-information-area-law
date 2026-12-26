"""Figures for the paper on the thermal area law with power-law interactions.

Run from the paper folder:  python code/make_figures.py
Every number plotted is computed here (exact enumeration, transfer matrices,
singular value decompositions or exact diagonalisation); the random seed is fixed.
"""
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11,
                     "axes.labelsize": 11, "legend.fontsize": 9.5, "figure.dpi": 150,
                     "pdf.fonttype": 42})
BLUE, RED, GREEN, GREY, GOLD = "#1f5f99", "#b03a2e", "#2e7d4f", "#7f7f7f", "#c99700"
rng = np.random.default_rng(7)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)
    print(name)


def box(ax, x, y, w, h, color, alpha=0.25, lw=1.0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor="none"))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, lw=lw))


def thresholds():
    d = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(d, d + 1, "o--", color=GREY, label="norm of the cut interaction: $d+1$")
    ax.plot(d, (d + 1) / 2, "s--", color=GREEN, label="clustered states: $(d+1)/2$")
    ax.plot(d, np.minimum((d + 3) / 2, 3), "D-", color=BLUE,
            label=r"all states, bounded site strength: $\min\{(d+3)/2,3\}$")
    hi = np.arange(3, 9)
    ax.fill_between(hi, (hi + 3) / 2, hi, color=RED, alpha=0.18,
                    label="all states, open range for $d\\geq4$")
    ax.plot(hi, (hi + 3) / 2, color=RED, lw=1)
    ax.plot(hi, hi, color=RED, lw=1)
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel(r"exponent $\alpha$")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_thresholds")


def setting():
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.0))
    L = 16
    for ax in axs:
        box(ax, 0, 0, L / 2, L, BLUE, 0.12)
        box(ax, L / 2, 0, L / 2, L, RED, 0.12)
        ax.plot([L / 2, L / 2], [0, L], "k", lw=1.6)
        pts = np.array(list(itertools.product(range(L), repeat=2))) + 0.5
        ax.plot(pts[:, 0], pts[:, 1], ".", color=GREY, ms=3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(L / 4, L + 0.5, "$A$", ha="center")
        ax.text(3 * L / 4, L + 0.5, "$B$", ha="center")
    for (p, q) in [((6.5, 12.5), (9.5, 11.5)), ((2.5, 3.5), (13.5, 6.5)), ((7.5, 7.5), (8.5, 7.5))]:
        axs[0].plot([p[0], q[0]], [p[1], q[1]], color="k", lw=1)
        axs[0].plot([p[0], q[0]], [p[1], q[1]], "ko", ms=4)
    r = 4
    for j in range(L // r):
        box(axs[1], L / 2 - r, j * r, r, r, BLUE, 0.35)
        box(axs[1], L / 2, j * r, r, r, RED, 0.35)
    axs[1].annotate("", (L / 2 - r, -0.8), (L / 2, -0.8), arrowprops=dict(arrowstyle="<->"))
    axs[1].text(L / 2 - r / 2, -2.0, "$r$", ha="center")
    save(fig, "fig_setting")


def balance():
    d, r, alpha = 2, 64, 2.5
    n, F = r ** d, r ** (d - alpha)
    k = np.logspace(0.3, 3.2, 300)
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axs[0]
    ax.loglog(k, k, color=BLUE, label="entropy cost estimate, $k$")
    ax.loglog(k, n * F / np.sqrt(k), color=RED, label=r"discarded modes, $nF/\sqrt{k}$")
    ax.loglog(k, k + n * F / np.sqrt(k), color="k", label="total")
    ax.axvline((n * F) ** (2 / 3), color=GREY, ls=":")
    ax.text((n * F) ** (2 / 3) * 1.1, 0.04, "$k=(nF)^{2/3}$", transform=ax.get_xaxis_transform())
    ax.set_xlabel("number of retained modes $k$")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax = axs[1]
    rs = 2.0 ** np.arange(0, 11)
    for a, c, lab in [(3.0, BLUE, r"$\alpha=3$ ($\eta=1/3$)"), (2.5, "k", r"$\alpha=5/2$ ($\eta=0$)"),
                      (2.1, RED, r"$\alpha=2.1$ ($\eta=-4/15$)")]:
        eta = (2 * a - d - 3) / 3
        ax.loglog(rs, rs ** (-eta), "o-", color=c, ms=3.5, label=lab)
    ax.set_xlabel("scale $r$")
    ax.set_ylabel("cost of one scale, divided by $b$")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_balance")


def pointer():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axs[0]
    z = np.linspace(-2, 2, 801)
    for j, c in zip(range(-2, 3), [GREY, BLUE, "k", RED, GOLD]):
        w = z - j
        p = np.where(np.abs(w) < 1, np.cos(np.pi * np.abs(w) / 2) ** 2, 0.0)
        ax.plot(z, p, color=c, label="$%d$" % j)
    ax.set_xlabel("$z$")
    ax.set_ylabel(r"$|\langle e_j,h(z)\rangle|^2$")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2))

    def moments(p, idx):
        q = p[p > 1e-15]
        return float(np.sqrt((p * idx ** 2).sum())), float(-(q * np.log(q)).sum())

    def recorded(zs, ws):
        j = np.floor(zs).astype(int)
        w = zs - j
        lo = j.min()
        p = np.zeros(j.max() - lo + 2)
        np.add.at(p, j - lo, ws * np.cos(np.pi * w / 2) ** 2)
        np.add.at(p, j - lo + 1, ws * np.sin(np.pi * w / 2) ** 2)
        return moments(p, np.arange(len(p)) + lo)

    def largest(beta):
        j = np.arange(-200, 201)
        p = np.exp(-beta * j.astype(float) ** 2)
        return moments(p / p.sum(), j)

    ax = axs[1]
    u = np.linspace(-8, 8, 160001)
    wu = np.exp(-u ** 2 / 2)
    wu /= wu.sum()
    g = [recorded(s * u, wu) for s in np.linspace(0.01, 8, 200)]
    two = [recorded(np.array([-s, s]), np.array([0.5, 0.5])) for s in np.linspace(0.005, 8, 1600)]
    mx = [largest(b) for b in np.logspace(1.3, -3, 300)]
    C = max(h / x for x, h in mx if x > 1e-3)
    bound = 1 + np.sqrt(2)
    assert C < bound
    ax.plot(*zip(*mx), color="k", label="largest entropy")
    ax.plot(*zip(*g), color=BLUE, ls="-.", label="Gaussian $z$")
    ax.plot(*zip(*two), color=RED, lw=0.9, label=r"$z=\pm a$")
    x = np.linspace(0, 8, 100)
    ax.plot(x, bound * x, color=GREY, ls="--", label=r"$(1+\sqrt{2})\,x$")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 6)
    ax.set_xlabel(r"$x=(\mathbb{E}Z^2)^{1/2}$")
    ax.set_ylabel("entropy of $Z$ (nats)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    print("largest entropy over x:", round(C, 3))
    fig.tight_layout()
    save(fig, "fig_pointer")


def proofmap():
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    nodes = {
        "env": (0.2, 4.6, "Lemma envelopes:\nnorms of $J_{xy}$"),
        "cut": (4.2, 4.6, "keep $k_r$ modes;\nresidual $\\leq k_r$"),
        "meas": (8.6, 4.6, "weak measurement\nof the $X_i$"),
        "ent": (0.2, 2.6, "Lemma entropy:\n$H(Z)\\leq C\\sum M_rk_r$"),
        "dist": (8.6, 2.6, "Lemma disturbance:\n$\\sum_x\\ell_x\\leq CT_r$"),
        "pred": (4.2, 2.6, "Lemma prediction:\n$\\sum s_i^2e_i^2\\leq CT_r$"),
        "prop": (4.2, 0.4, "Proposition:\n$I\\leq Cgb+Cb\\sum r^{-\\eta}$"),
    }
    for key, (x, y, text) in nodes.items():
        box(ax, x, y, 3.0, 1.1, BLUE if key != "prop" else RED, 0.14)
        ax.text(x + 1.5, y + 0.55, text, ha="center", va="center")
    arrows = [("env", "cut"), ("cut", "meas"), ("cut", "ent"), ("meas", "dist"), ("dist", "pred"),
              ("ent", "prop"), ("pred", "prop"), ("dist", "prop")]
    for a, b in arrows:
        x1, y1 = nodes[a][0], nodes[a][1]
        x2, y2 = nodes[b][0], nodes[b][1]
        if y1 == y2:
            p = (x1 + 3.0, y1 + 0.55) if x2 > x1 else (x1, y1 + 0.55)
            q = (x2, y2 + 0.55) if x2 > x1 else (x2 + 3.0, y2 + 0.55)
        else:
            p = (x1 + 1.5, y1)
            q = (x2 + 1.5 + 0.8 * np.sign(x1 - x2), y2 + 1.1)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color="k", lw=0.9))
    save(fig, "fig_proofmap")


def scales():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax = axs[0]
    H = 16
    ax.plot([0, 0], [0, H], "k", lw=1.6)
    for r, x0, c in [(2, 0, BLUE), (4, 0, GREEN), (8, 0, GOLD)]:
        off = {2: 12, 4: 6, 8: -3}[r]
        y = max(off, -0.0)
        y = {2: 13, 4: 8, 8: 0}[r]
        box(ax, -r, y, r, min(r, H - y), c, 0.3)
        box(ax, 0, y, r, min(r, H - y), c, 0.3)
        ax.annotate("", (r * 0.6, y + r * 0.6), (-r * 0.6, y + r * 0.35),
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.9))
        ax.text(r + 0.4, y + r / 2 - 0.3, "$r=%d$" % r)
    ax.set_xlim(-9, 12)
    ax.set_ylim(-1, H + 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax = axs[1]
    levels = np.arange(8)
    Tr = 2.0 ** (-levels * (1 + 2 * 0.0))
    ax.bar(levels, np.sqrt(Tr), color=BLUE, alpha=0.6)
    ax.set_xticks(levels, ["$%d$" % (2 ** j) for j in levels])
    ax.set_xlabel(r"scale $r$, in the order of the measurements ($\eta=0$)")
    ax.set_ylabel(r"$(T_r/b)^{1/2}$")
    ax.annotate("later groups add\nat most these", (3, 0.42), (4.2, 0.72),
                arrowprops=dict(arrowstyle="->"), ha="center")
    fig.tight_layout()
    save(fig, "fig_scales")


def spectrum():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
    alpha = 2.5
    rs = [4, 8, 16, 32]
    ks = []
    for r, c in zip(rs, [GREY, GREEN, BLUE, RED]):
        g = np.array(list(itertools.product(range(r), repeat=2)))
        x = g + [-r, 0]
        y = g
        dist = np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=2)
        J = np.where((dist >= r) & (dist < 2 * r), np.maximum(dist, 1.0) ** (-alpha), 0.0)
        for M, ls in [(J * rng.choice([-1.0, 1.0], size=J.shape), "-"), (J, ":")]:
            s = np.linalg.svd(M, compute_uv=False)
            s = s[s > 1e-12 * s[0]]
            F = np.linalg.norm(M)
            i = np.arange(1, len(s) + 1)
            axs[0].loglog(i, s / F, ls, color=c, label="$r=%d$" % r if ls == "-" else None)
        ks.append((r * r * np.linalg.norm(J)) ** (2 / 3))
    i = np.arange(1, 1025)
    axs[0].loglog(i, 1 / np.sqrt(i), "k--", label=r"$i^{-1/2}$")
    axs[0].set_ylim(1e-3, 2)
    axs[0].set_xlabel("index $i$")
    axs[0].set_ylabel("$s_i/F$")
    axs[0].legend(frameon=False, loc="lower left")
    axs[1].loglog(rs, ks, "o-", color=BLUE, label="$(nF)^{2/3}$ computed")
    rr = np.array(rs, float)
    axs[1].loglog(rr, ks[-1] * (rr / rs[-1]) ** 1.0, "k--", label="slope $d-1-\\eta=1$")
    axs[1].loglog(rr, rr ** 2, ":", color=GREY, label="all modes, $r^2$")
    axs[1].set_xlabel("scale $r$")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_spectrum")


def chain():
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0, -1.0]).astype(complex)
    P = [np.eye(2, dtype=complex), X, Y, Z]

    sP = [sp.csr_matrix(m) for m in P]

    def embed(ops, L):
        out = sp.identity(1, dtype=complex, format="csr")
        for s in range(L):
            out = sp.kron(out, ops.get(s, sP[0]), format="csr")
        return out

    def herm(dim):
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        a = a + a.conj().T
        return a / np.linalg.norm(a, 2)

    def entropy(rho):
        w = np.linalg.eigvalsh(rho)
        w = w[w > 1e-14]
        return -(w * np.log(w)).sum()

    Ls = [2, 4, 6, 8]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
    for ax, alpha in zip(axs, [1.0, 2.0, 3.0]):
        med, worst, bound = [], [], []
        for L in Ls:
            vals, bnds = [], []
            for _ in range(6):
                dim = 2 ** L
                H = np.zeros((dim, dim), complex)
                HAB = np.zeros((dim, dim), complex)
                for x in range(L):
                    H += embed({x: sp.csr_matrix(herm(2))}, L).toarray()
                    for y in range(x + 1, L):
                        c = herm(4)
                        coeff = [[np.trace(np.kron(P[a], P[b]) @ c) / 4 for b in range(4)] for a in range(4)]
                        term = sp.csr_matrix((dim, dim), dtype=complex)
                        for a, b in itertools.product(range(4), repeat=2):
                            term = term + coeff[a][b] * embed({x: sP[a], y: sP[b]}, L)
                        term = (term * (2.0 * (y - x) ** (-alpha))).toarray()
                        H += term
                        if x < L // 2 <= y:
                            HAB += term
                w, v = np.linalg.eigh(H)
                p = np.exp(-(w - w.min()))
                p /= p.sum()
                rho = (v * p) @ v.conj().T
                m = 2 ** (L // 2)
                t = rho.reshape(m, m, m, m)
                rA = np.einsum("ikjk->ij", t)
                rB = np.einsum("kikj->ij", t)
                s_full = -(p[p > 1e-14] * np.log(p[p > 1e-14])).sum()
                vals.append(entropy(rA) + entropy(rB) - s_full)
                bnds.append(2 * np.linalg.norm(HAB, 2))
            med.append(np.median(vals))
            worst.append(max(vals))
            bound.append(max(bnds))
            assert all(a <= b + 1e-9 for a, b in zip(vals, bnds))
        ax.semilogy(Ls, bound, "s--", color=GREY, label=r"bound $2\|H_{AB}\|$")
        ax.semilogy(Ls, worst, "o-", color=RED, label="largest $I$")
        ax.semilogy(Ls, med, "o-", color=BLUE, label="median $I$")
        ax.set_title(r"$\alpha=%g$" % alpha, fontsize=11)
        ax.set_xlabel("$L$")
        ax.set_xticks(Ls)
    axs[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    save(fig, "fig_chain")


def cell_second_moment(h, K):
    """E X^2 for the free h-by-h square, by a transfer matrix over the rows."""
    states = np.array(list(itertools.product([-1, 1], repeat=h)))
    inrow = (states[:, :-1] * states[:, 1:]).sum(axis=1)
    mag = states.sum(axis=1).astype(float)
    between = states @ states.T
    w_row = np.exp(K * (inrow - (h - 1)))
    T = np.exp(K * (between - h))
    z0 = w_row.copy()
    z1 = w_row * mag
    z2 = w_row * mag ** 2
    for _ in range(h - 1):
        a0, a1, a2 = T @ z0, T @ z1, T @ z2
        z0 = w_row * a0
        z1 = w_row * (a1 + mag * a0)
        z2 = w_row * (a2 + 2 * mag * a1 + mag ** 2 * a0)
        s = z0.sum()
        z0, z1, z2 = z0 / s, z1 / s, z2 / s
    return z2.sum() / z0.sum() / h ** 4


def cells():
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.4))
    h, K, side = 4, 0.9, 16
    states = np.array(list(itertools.product([-1, 1], repeat=h * h))).reshape(-1, h, h)
    E = (states[:, :, :-1] * states[:, :, 1:]).sum(axis=(1, 2)) + (states[:, :-1, :] * states[:, 1:, :]).sum(axis=(1, 2))
    p = np.exp(K * (E - E.max()))
    p /= p.sum()
    pick = rng.choice(len(states), size=(side // h) ** 2, p=p)
    conf = np.block([[states[pick[i * (side // h) + j]] for j in range(side // h)] for i in range(side // h)])
    axs[0].imshow(conf, cmap="coolwarm", vmin=-1.4, vmax=1.4)
    for k in range(h, side, h):
        axs[0].axhline(k - 0.5, color="k", lw=1.2)
        axs[0].axvline(k - 0.5, color="k", lw=1.2)
    axs[0].set_xticks([])
    axs[0].set_yticks([])
    H = np.array([[1]])
    while len(H) < 16:
        H = np.block([[H, H], [H, -H]])
    axs[1].imshow(H, cmap="coolwarm", vmin=-1.4, vmax=1.4)
    axs[1].set_xlabel("cell of the box in $B$")
    axs[1].set_ylabel("cell of the box in $A$")
    Ks = np.linspace(0.2, 1.6, 40)
    for hh, c in [(2, GREY), (4, GREEN), (8, BLUE), (10, RED)]:
        axs[2].plot(Ks, [cell_second_moment(hh, k) for k in Ks], color=c, label="$h=%d$" % hh)
    axs[2].axhline(0.99, color="k", ls="--", lw=0.9)
    axs[2].set_xlabel("coupling $K$")
    axs[2].set_ylabel(r"$\mathbb{E}X^2$")
    axs[2].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_cells")


def pair_information(m, t):
    """Exact I(X;Y) for X, Y uniform on {-1,1}^m tilted by exp(t X^T U Y)."""
    U = np.array([[1.0]])
    while len(U) < m:
        U = np.block([[U, U], [U, -U]])
    U /= np.sqrt(m)
    x = np.array(list(itertools.product([-1.0, 1.0], repeat=m)))
    z = x @ U
    g = np.log(np.cosh(t * z)).sum(axis=1)
    top = g.max()
    w = np.exp(g - top)
    P = top + np.log(w.mean())
    px = w / w.sum()
    EW = (px * (z * np.tanh(t * z)).sum(axis=1)).sum()
    # by symmetry of U the two marginals give the same expectation
    return t * EW + P - 2 * (px * g).sum()


def pair():
    assert np.allclose(pair_information(1, 0.25),
                       np.log(2) + sum(q * np.log(q) for q in [(1 + np.tanh(0.25)) / 2, (1 - np.tanh(0.25)) / 2]))
    ms = [1, 2, 4, 8, 16]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
    vals = [pair_information(m, 0.25) for m in ms]
    axs[0].plot(ms, vals, "o-", color=BLUE, label="exact, $t=1/4$")
    axs[0].plot(ms, [0.01 * m for m in ms], "--", color=GREY, label="$0.01\\,m$")
    axs[0].set_xlabel("number of variables $m$")
    axs[0].set_ylabel("$I$ (nats)")
    axs[0].legend(frameon=False)
    ts = np.linspace(0, 2, 41)
    for m, c in [(1, GREY), (4, GREEN), (16, BLUE)]:
        axs[1].plot(ts, [pair_information(m, t) / m for t in ts], color=c, label="$m=%d$" % m)
    axs[1].axvline(0.25, color="k", ls=":", lw=0.9)
    axs[1].set_xlabel("coupling $t$")
    axs[1].set_ylabel("$I/m$")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_pair")
    print("pair values", [round(float(v), 4) for v in vals])


def packing():
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    H = 32
    ax.plot([0, 0], [0, H], "k", lw=1.8)
    for r, c in [(2, BLUE), (4, GREEN), (8, GOLD)]:
        # slab of depths r .. 2r-1 on both sides
        for j in range(H // r):
            y = j * r
            shade = 0.45 if j % 2 == 0 else 0.22
            box(ax, -2 * r, y, r, r, c, shade)
            box(ax, r, y, r, r, c, shade)
        ax.annotate("", (1.5 * r, H + 0.7 + r / 4), (-1.5 * r, H + 0.7 + r / 4),
                    arrowprops=dict(arrowstyle="<->", color=c, connectionstyle="arc3,rad=0.0"))
        ax.text(1.5 * r, -5.2 if r == 4 else -2.4, "$r=%d$" % r, ha="center", color="k")
    ax.text(-12, H + 4.6, "$A$", ha="center")
    ax.text(12, H + 4.6, "$B$", ha="center")
    ax.set_xlim(-18, 18)
    ax.set_ylim(-6.5, H + 6)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig_packing")


def below():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
    rs = 4.0 ** np.arange(1, 13)
    for a, c in [(2.0, RED), (2.25, BLUE), (2.4, GREEN)]:
        h = 2.0 ** np.round(np.log2(rs ** ((a - 1) / 3)))
        axs[0].loglog(rs, rs / h ** 2, "o-", ms=3.5, color=c, label=r"$\alpha=%g$" % a)
        axs[0].loglog(rs, rs ** ((5 - 2 * a) / 3), "--", color=c, lw=0.9)
    axs[0].set_xlabel("scale $r$")
    axs[0].set_ylabel("$r/h^2$")
    axs[0].legend(frameon=False)
    a = np.linspace(2, 3, 200)
    axs[1].plot(a, np.where(a < 2.5, (8 - 2 * a) / 3, 1.0), color="k")
    axs[1].plot([2.5], [1.0], "o", color=RED)
    axs[1].annotate(r"$L\log L$ at $\alpha=5/2$", (2.5, 1.0), (2.55, 1.15),
                    arrowprops=dict(arrowstyle="->"))
    axs[1].set_xlabel(r"$\alpha$")
    axs[1].set_ylabel(r"exponent of $L$ in the worst case, $d=2$")
    axs[1].set_ylim(0.9, 1.4)
    fig.tight_layout()
    save(fig, "fig_below")


def interval_law(n, lam=3.0, beta=4.0):
    """Law of the average spin of the free long-range interval of n sites."""
    s = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=np.int8)
    E = np.zeros(len(s))
    for dist in range(1, n):
        p = 1 - np.exp(-lam) if dist == 1 else 1 - np.exp(-beta / dist ** 2)
        E += np.arctanh(p) * (s[:, :-dist] * s[:, dist:]).sum(axis=1)
    w = np.exp(E - E.max())
    w /= w.sum()
    up = ((s == 1).sum(axis=1)).astype(int)
    law = np.bincount(up, weights=w, minlength=n + 1)
    return (2 * np.arange(n + 1) - n) / n, law


def pair_of_intervals(n, t=1.0):
    x, p = interval_law(n)
    joint = np.outer(p, p) * np.exp(t * np.outer(x, x))
    joint /= joint.sum()
    prod = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    m = joint > 0
    return (joint[m] * np.log(joint[m] / prod[m])).sum(), (p * x ** 2).sum()


def oned():
    fig, axs = plt.subplots(2, 1, figsize=(9.2, 4.8), gridspec_kw={"height_ratios": [1, 1.5]})
    ax = axs[0]
    ax.plot([-34, 34], [0, 0], color=GREY, lw=0.8)
    ax.plot([0, 0], [-1, 1], "k", lw=1.8)
    for R, c, lift in [(2, BLUE, 1.2), (4, GREEN, 2.2), (8, GOLD, 3.4)]:
        box(ax, -4 * R, -0.35, 2 * R, 0.7, c, 0.45)
        box(ax, 2 * R, -0.35, 2 * R, 0.7, c, 0.45)
        ax.add_patch(FancyArrowPatch((-3 * R, 0.4), (3 * R, 0.4), connectionstyle="arc3,rad=-0.25",
                                     arrowstyle="<|-|>", mutation_scale=10, color=c))
        ax.text(3 * R, -1.3, "$R=%d$" % R, ha="center")
    ax.set_xlim(-34, 34)
    ax.set_ylim(-1.8, 5)
    ax.axis("off")
    ns = list(range(2, 21, 2))
    res = [pair_of_intervals(n) for n in ns]
    ax = axs[1]
    ax.plot(ns, [r[0] for r in res], "o-", color=BLUE, label="$I(X;Y)$, $t=1$")
    ax.plot(ns, [r[1] for r in res], "s-", color=RED, label=r"$\mathbb{E}X^2$ of one interval")
    ax.axhline(0.125, color=GREY, ls="--", lw=0.9, label="$1/8$")
    ax.set_xticks(ns)
    ax.set_xlabel("length $2R$ of each interval")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=3, loc="center right")
    fig.tight_layout()
    save(fig, "fig_oned")
    print("oned", [(n, round(float(a), 3), round(float(b), 3)) for n, (a, b) in zip(ns, res)])


if __name__ == "__main__":
    import sys

    todo = sys.argv[1:] or ["thresholds", "setting", "balance", "pointer", "proofmap", "scales",
                            "spectrum", "chain", "cells", "pair", "packing", "below", "oned"]
    for name in todo:
        globals()[name]()
