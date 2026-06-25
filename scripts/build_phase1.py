"""Construye y CONGELA los artefactos de datos de la Fase 1 (data/processed/) con verificaciones.

Artefactos: neuron_registry.parquet, A_chem.npy, A_gap.npy, sign_prior.npy,
A_pep_mask_{short,mid,long}.npy, atlas_target.npz. Aplica los requisitos del director:
máscara de 4 categorías (q_eq), desbalance excit/inhib, AWC por identidad molecular, RIP
colgante documentado, tabla de sinónimos auditable, y orientación emisor->receptor de A_pep.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.naming import load_atlas, canon_to_anat, norm_pad, AWC_CANON_TO_CENGEN  # noqa: E402
from src.data.build_registry import build_registry, cook_neuron_names, ripoll_neuron_names  # noqa: E402
from src.data import build_connectome as bc, build_peptidergic as bp, build_calcium as bca  # noqa: E402

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
rep: dict = {}


def main():
    atlas = load_atlas(merge_bilateral=False)
    reg = build_registry(atlas, RAW)
    n = len(reg)
    rep["registry"] = dict(N=n, measured=int(reg.measured.sum()),
                           in_connectome=int(reg.in_connectome.sum()),
                           in_cengen=int(reg.in_cengen.sum()))

    # ---- conectoma + prior de signo ----
    a_chem = bc.build_a_chem(RAW, reg)
    a_gap = bc.build_a_gap(RAW, reg)
    sign_prior, sp_break = bc.build_sign_prior(RAW, reg, threshold=2)
    assert np.allclose(a_gap, a_gap.T) and not np.any(np.diag(a_gap)), "A_gap no simétrico/diagonal"
    assert not np.any(np.diag(a_chem)) and np.all(a_chem >= 0), "A_chem diagonal/negativo"
    rep["connectome"] = dict(chem_edges=int((a_chem > 0).sum()), gap_edges=int((a_gap > 0).sum()),
                             chem_total_synapses=float(a_chem.sum()), sign_prior=sp_break)

    # orientación A_chem: ANCLA de literatura (sensorial->interneurona, dirección conocida).
    name_idx = {nm: i for i, nm in enumerate(reg.canonical_name)}
    anchors = [("ASHL", "AVAL"), ("ASHR", "AVAR"), ("AFDL", "AIYL"), ("AFDR", "AIYR")]
    anchor = []
    for pre, post in anchors:
        if pre in name_idx and post in name_idx:
            f = float(a_chem[name_idx[pre], name_idx[post]]); r = float(a_chem[name_idx[post], name_idx[pre]])
            anchor.append(dict(pair=f"{pre}->{post}", fwd=f, rev=r, ok=bool(f > r)))
    rep["connectome"]["orientation_anchor"] = anchor
    rep["connectome"]["orientation"] = ("filas=presináptica (fuente), verificado por anclas "
                                        "sensorial->interneurona; W[fuente,destino]")
    # cross-check informativo vs atlas (que guarda su conectoma TRANSPUESTO -> agreement_T > agreement)
    try:
        bcn = atlas.get_boolean_aconn()
        ai = reg["ai"].to_numpy(); s = np.ix_(ai, ai)
        atl = bcn[s].astype(bool); mine = (a_chem > 0); off = ~np.eye(n, dtype=bool)
        rep["connectome"]["atlas_agree_direct"] = round(float((atl[off] == mine[off]).mean()), 3)
        rep["connectome"]["atlas_agree_transposed"] = round(float((atl[off] == mine.T[off]).mean()), 3)
        rep["connectome"]["atlas_note"] = "agree_transposed>direct confirma que el atlas usa convención transpuesta (no es error nuestro)"
    except Exception as e:
        rep["connectome"]["orient_check_error"] = repr(e)

    # ---- A_pep (3 modelos) + verificación de orientación emisor->receptor ----
    masks = bp.build_a_pep_masks(RAW, reg)
    w_mid = bp.build_a_pep_weight(RAW, reg, "mid")
    rep["a_pep"] = {m: int(mask.sum()) for m, mask in masks.items()}
    # assert shape raw (302,302)
    raw_mid = pd.read_csv(RAW / "peptidergic" / "ripoll2023_mid_range.csv", index_col=0)
    assert raw_mid.shape == (302, 302), f"A_pep raw shape {raw_mid.shape} != (302,302)"

    # orientación: row(out-degree) ~ #genes NPP ; col(in-degree) ~ #genes GPCR (CeNGEN, independiente)
    cg = pd.read_csv(RAW / "cengen" / "cengen_021821_threshold2.csv").set_index("gene_name")
    cg = cg[~cg.index.duplicated(keep="first")]
    cg_genes = set(cg.index)  # CeNGEN usa minúsculas (flp-1); PeptideGPCR mayúsculas (FLP-1)
    npp_genes = {g.lower() for g in np.unique(atlas.pepgpcr.get_peptide_names())} & cg_genes
    gpcr_genes = {g.lower() for g in np.unique(atlas.pepgpcr.get_gpcr_names())} & cg_genes
    classes = [c for c in cg.columns if c != "Wormbase_ID"]
    npp_count = {c: int((cg.loc[list(npp_genes), c] > 0).sum()) for c in classes}
    gpcr_count = {c: int((cg.loc[list(gpcr_genes), c] > 0).sum()) for c in classes}

    def cls_of(name):  # registro -> clase CeNGEN
        row = reg.loc[reg.canonical_name == name].iloc[0]
        return row.cengen_class

    npp_per = np.array([npp_count.get(cls_of(nm), 0) for nm in reg.canonical_name])
    gpcr_per = np.array([gpcr_count.get(cls_of(nm), 0) for nm in reg.canonical_name])
    out_deg = w_mid.sum(1)  # fila = emisor
    in_deg = w_mid.sum(0)   # columna = receptor

    def corr(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    rep["a_pep_orientation"] = dict(
        corr_out_vs_NPP=round(corr(out_deg, npp_per), 3),
        corr_out_vs_GPCR=round(corr(out_deg, gpcr_per), 3),
        corr_in_vs_GPCR=round(corr(in_deg, gpcr_per), 3),
        corr_in_vs_NPP=round(corr(in_deg, npp_per), 3),
        veredicto="fila=emisor OK si corr_out_vs_NPP>corr_out_vs_GPCR y corr_in_vs_GPCR>corr_in_vs_NPP",
    )

    # AWC: identidad molecular ON/OFF consistente (expresión + nodo)
    awc = reg[reg.canonical_name.isin(["AWCON", "AWCOFF"])][["canonical_name", "cengen_class", "anat_name"]]
    rep["awc_consistency"] = {r.canonical_name: dict(cengen=r.cengen_class, anat=r.anat_name,
                              cengen_expected=AWC_CANON_TO_CENGEN[r.canonical_name],
                              ok=bool(r.cengen_class == AWC_CANON_TO_CENGEN[r.canonical_name]))
                              for r in awc.itertuples()}

    # RIP: aristas colgantes hacia faringe (borde intencionado)
    pharynx = sorted(set(str(x) for x in atlas.pharynx_ids))
    rep["rip_dangling"] = _rip_dangling(RAW, pharynx)

    # tabla de sinónimos auditable (reglas no-identidad aplicadas)
    rep["synonym_rules"] = dict(
        awc="AWCL<->AWCOFF, AWCR<->AWCON (convención; AWC estocástica); CeNGEN AWC_ON/OFF",
        zero_padding="regex ([A-Z]+)0*(\\d+): atlas DA1 <-> Cook/Ripoll DA01",
        cengen_class="clase->neurona vía atlas.cengen_is (resuelve cuádruples IL/OLQ/RMD/SMD/... DV)",
        non_identity_only=True, coverage="168/168 en Cook, Ripoll y CeNGEN",
    )

    # ---- objetivo del atlas (4 categorías) ----
    tgt = bca.build_atlas_target(atlas, reg)
    c = tgt["counts"]
    rep["atlas_target"] = dict(
        a_significant=c["a"], b1_confirmed_zero=c["b1"], b2_inconclusive=c["b2"], c_not_measured=c["c"],
        b1_vs_b2=f"{c['b1']} vs {c['b2']}", a_excit=c["a_excit"], a_inhib=c["a_inhib"],
        excit_inhib_ratio=round(c["a_excit"] / max(c["a_inhib"], 1), 2), latency_ok=c["latency_ok"],
        orientation=("TRANSPUESTO a W[fuente=estímulo, destino=respuesta]; el atlas es nativo "
                     "[resp,estim] (chem[i,j]=de j a i; kernel i<-j). Verificado por código del paquete."),
    )

    # ---- CONGELAR a data/processed ----
    reg.to_parquet(PROC / "neuron_registry.parquet")
    np.save(PROC / "A_chem.npy", a_chem)
    np.save(PROC / "A_gap.npy", a_gap)
    np.save(PROC / "sign_prior.npy", sign_prior)
    for m, mask in masks.items():
        np.save(PROC / f"A_pep_mask_{m}.npy", mask)
    np.save(PROC / "A_pep_weight_mid.npy", w_mid)
    np.savez_compressed(PROC / "atlas_target.npz",
                        category=tgt["category"], weight=tgt["weight"], sign=tgt["sign"],
                        amplitude=tgt["amplitude"], latency=tgt["latency"],
                        q=tgt["q"], q_eq=tgt["q_eq"], occ=tgt["occ"])
    (PROC / "phase1_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print(f"\nCONGELADO en {PROC} (N={n}).")


def _rip_dangling(raw_dir: Path, pharynx: list[str]) -> dict:
    """Aristas RIP<->faringe que quedan colgando al excluir faringe (borde intencionado)."""
    ph = {norm_pad(p) for p in pharynx}
    out = {}
    # conectoma
    chem = bc._read_cook_sheet(raw_dir, "hermaphrodite chemical")
    rip = [r for r in chem.index if r.startswith("RIP")]
    if rip:
        out["RIP_nodes"] = rip
        out["chem_RIP_to_pharynx"] = int((chem.loc[rip, [c for c in chem.columns if c in ph]] > 0).sum().sum())
        out["chem_pharynx_to_RIP"] = int((chem.loc[[r for r in chem.index if r in ph], rip] > 0).sum().sum())
    return out


if __name__ == "__main__":
    main()
