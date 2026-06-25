"""Genera las figuras de la memoria UTAMED DESDE LOS ARTEFACTOS REALES (data/processed/*.json).
Imprime los valores computados para cruzarlos contra las tablas de los capitulos (integridad).

Salida: results/figures/fig3_acto2_nulos.png, fig4_acto3_signo.png, fig5_esquema_dual.png
Uso: .venv/Scripts/python.exe scripts/fig_tfm.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NAVY = "#1f1451"
TEAL = "#1aa890"
RED = "#c0392b"
GREY = "#7f8c8d"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#444", "axes.linewidth": 0.8,
                     "figure.dpi": 200, "savefig.dpi": 200})


def er_delta(path: Path):
    d = json.loads(path.read_text())
    seeds = sorted({int(k.split(":")[0]) for k in d})
    deltas = []
    for s in seeds:
        real = d.get(f"{s}:real", {}).get("amp_corr_sig_wireless")
        rands = [d[f"{s}:rand{i}"]["amp_corr_sig_wireless"] for i in range(5) if f"{s}:rand{i}" in d]
        rands = [r for r in rands if r == r]  # drop NaN
        if real is None or real != real or not rands:
            continue
        deltas.append(real - float(np.mean(rands)))
    deltas = np.array(deltas)
    p = float(stats.ttest_1samp(deltas, 0).pvalue) if len(deltas) > 1 else float("nan")
    return float(deltas.mean()) if len(deltas) else float("nan"), p, len(deltas)


def fig3_acto2():
    grado = json.loads((PROC / "poscontrol.json").read_text())
    gx = [r["pep_scale"] for r in grado]
    gy = [r["real_minus_random_mean"] for r in grado]
    gp = [r["ttest_p"] for r in grado]
    er_scales = [0.0, 0.6, 1.0, 2.0]
    ex, ey, ep = [], [], []
    print("== Fig3 ER (recomputado desde ckpts) ==")
    for ps in er_scales:
        f = PROC / f"poscontrol_er_ps{ps}_ckpt.json"
        dmean, p, n = er_delta(f)
        ex.append(ps); ey.append(dmean); ep.append(p)
        print(f"  ER pep_scale={ps}: delta={dmean:+.4f} p={p:.3f} (n={n})")
    print("== Fig3 GRADO (desde poscontrol.json) ==")
    for x, y, p in zip(gx, gy, gp):
        print(f"  GRADO pep_scale={x}: delta={y:+.4f} p={p:.3f}")

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.axhline(0, color=GREY, lw=0.9, ls=":")
    ax.plot(gx, gy, "-o", color=NAVY, lw=1.8, ms=6, label="Nulo de grado preservado")
    ax.plot(ex, ey, "-s", color=TEAL, lw=1.8, ms=6, label="Nulo Erdős–Rényi (más débil)")
    for x, y, p in zip(gx, gy, gp):
        if p < 0.05:
            ax.annotate("*", (x, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", color=NAVY, fontsize=15, fontweight="bold")
    for x, y, p in zip(ex, ey, ep):
        if p < 0.05:
            ax.annotate("*", (x, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", color=TEAL, fontsize=15, fontweight="bold")
    ax.axvspan(1.4, 2.15, color="#f1c40f", alpha=0.12)
    ax.text(2.0, ax.get_ylim()[1], "péptido\ndominante", ha="center", va="top",
            fontsize=8.5, color="#9a7d0a")
    ax.set_xlabel("Contribución peptidérgica generativa")
    ax.set_ylabel("Ventaja de la estructura real\nsobre su barajado")
    ax.set_title("La estructura específica solo se separa de su nulo al extremo dominante",
                 fontsize=10.5, color=NAVY)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.text(0.02, -0.30, "* p<0,05 (prueba t pareada). Ambos nulos convergen: ninguno detecta en el "
            "régimen realista (contribución ≤ 1).", transform=ax.transAxes, fontsize=8, color=GREY)
    fig.tight_layout()
    out = FIG / "fig3_acto2_nulos.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("OK", out)


def _sem(vals):
    v = np.array(vals, float)
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def fig4_acto3():
    neu = json.loads((PROC / "triage_sign_neuron.json").read_text())["by_j"]
    rec = json.loads((PROC / "triage_sign_receptors_v2.json").read_text())
    naive = neu["auc_naive_mean"]; expr = neu["auc_upgrade_mean"]
    naive_sem = _sem([s["auc_naive"] for s in neu["per_seed"]])
    expr_sem = _sem([s["auc_upgrade"] for s in neu["per_seed"]])
    rR = rec["auc_receptors_mean"]; rN = rec["auc_random_nonrec_mean"]
    rR_sem = _sem([s["auc_receptors"] for s in rec["per_seed"]])
    rN_sem = _sem([s["auc_random_nonrec_mean"] for s in rec["per_seed"]])
    print("== Fig4 Acto3 ==")
    print(f"  by_j: naive={naive:.3f} expr={expr:.3f} delta={neu['delta_mean']:+.3f} p={neu['ttest_p']:.2g}")
    print(f"  receptores={rR:.3f} aleatorio-no-rec={rN:.3f} delta={rec['delta_clean_mean']:+.3f} "
          f"p={rec['delta_clean_ttest_p']:.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 4.2))
    for ax in (a1, a2):
        ax.axhline(0.5, color=GREY, lw=0.9, ls=":")
        ax.set_ylim(0.40, 0.72)
        ax.set_ylabel("AUC del signo")
    a1.bar([0, 1], [naive, expr], yerr=[naive_sem, expr_sem], capsize=4,
           color=[GREY, TEAL], width=0.6)
    a1.set_xticks([0, 1]); a1.set_xticklabels(["NT presináptico\n(regla ingenua)", "Expresión\npostsináptica"])
    a1.set_title(f"Generaliza a neuronas no vistas\nΔAUC=+{neu['delta_mean']:.3f}  "
                 f"(p={neu['ttest_p']:.1e}, split por neurona)", fontsize=9.5, color=NAVY)
    a2.bar([0, 1], [rN, rR], yerr=[rN_sem, rR_sem], capsize=4,
           color=[GREY, NAVY], width=0.6)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["Panel aleatorio\n(no-receptores)", "Panel de\nreceptores (87)"])
    a2.set_title(f"Específica de receptores\nΔAUC=+{rec['delta_clean_mean']:.3f}  "
                 f"(p={rec['delta_clean_ttest_p']:.3f})", fontsize=9.5, color=NAVY)
    a1.text(0.5, 0.505, "azar", color=GREY, fontsize=8, ha="center")
    fig.suptitle("La identidad molecular contiene señal específica del signo (efecto modesto)",
                 fontsize=10.5, color=NAVY, y=1.02)
    fig.tight_layout()
    out = FIG / "fig4_acto3_signo.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("OK", out)


def fig5_esquema():
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)

    def box(x, y, w, h, text, fc, ec=NAVY, fs=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=NAVY)

    def arrow(x1, y1, x2, y2, style="-|>", color=NAVY, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                     lw=1.4, color=color, linestyle=ls))

    # Conectoma (3 capas)
    ax.text(1.5, 5.6, "Conectoma (estructura fija)", ha="center", fontsize=9.5,
            color=NAVY, fontweight="bold")
    box(0.2, 4.1, 2.6, 0.7, "A_chem  (químico, dirigido)", "#e8e6f2", fs=8.5)
    box(0.2, 3.2, 2.6, 0.7, "A_gap  (eléctrico, simétrico)", "#e8e6f2", fs=8.5)
    box(0.2, 2.3, 2.6, 0.7, "A_pep  (peptidérgico)", "#d8f3ec", ec=TEAL, fs=8.5)
    ax.text(1.5, 1.95, "restringido por co-expresión\nNPP–receptor (CeNGEN)", ha="center",
            va="top", fontsize=7.2, color=TEAL)

    # Dinamica
    box(3.7, 2.7, 2.4, 1.6, "DualGraphDynamics\n\n v  (voltaje)\n s  (peptidérgico lento)\n c  (calcio)",
        "#fdf3d8", ec="#b7950b", fs=8.5)
    # Observacion / objetivo
    box(7.1, 3.1, 2.6, 0.9, "Observación de calcio\n→ R[i,j] por par", "#e8e6f2", fs=8.5)
    box(7.1, 1.7, 2.6, 0.9, "Atlas de propagación\n(objetivo supervisado)", "#fbe4e0",
        ec=RED, fs=8.2)

    arrow(2.8, 3.5, 3.7, 3.5)
    arrow(6.1, 3.5, 7.1, 3.5)
    arrow(8.4, 3.1, 8.4, 2.6, color=RED)
    ax.text(8.55, 2.85, "ajuste", fontsize=7.5, color=RED, va="center")
    ax.text(3.25, 3.7, "prior\nestructural", fontsize=7, color=NAVY, ha="center", va="bottom")

    ax.set_title("Modelo de grafo dual restringido por el conectoma", fontsize=10.5, color=NAVY)
    fig.tight_layout()
    out = FIG / "fig5_esquema_dual.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("OK", out)


if __name__ == "__main__":
    fig3_acto2()
    fig4_acto3()
    fig5_esquema()
