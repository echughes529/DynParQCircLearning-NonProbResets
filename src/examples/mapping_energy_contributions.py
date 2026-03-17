#!/usr/bin/env python3
"""
plot_term_contributions_vs_h.py

Make plots of energy-term contributions vs h for the toric-code DPQC ansatz.

Outputs (saved to outputs/debug_term_contributions/):
  - stacked_family_contribs_*.png    (stars/plaquettes/field/other vs h)
  - heatmap_term_contribs_*.png      (per-term contribution heatmap vs h)
  - topK_varying_terms_*.png         (optional; most varying terms vs h)

Run:
  python src/examples/plot_term_contributions_vs_h.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Make repo importable when running as a script
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(THIS_DIR)))
sys.path.append(REPO_ROOT)

from src.find_gs import ToricCodeAnsatz
from src.utilities.generate_toric_code_hamiltonian import ToricCode
from src.utilities.generate_ansatz import construct_dyn_circuit_toriccodelattice

import tensorcircuit.quantum as qu
from tensorcircuit.templates.measurements import sparse_expectation


# --------------------------- Helpers for unpacking optimize() ---------------------------

def _unpack_optimize_result(opt_res):
    """
    Tries to handle different ToricCodeAnsatz.optimize() return signatures.

    Expected common patterns:
      - (energies, params)
      - {"energies": ..., "params": ...}
      - object with attributes energies/params
    """
    if isinstance(opt_res, tuple) and len(opt_res) >= 2:
        return opt_res[0], opt_res[1]

    if isinstance(opt_res, dict):
        # try common keys
        for ek in ["energies", "energy", "final_E", "E", "losses"]:
            if ek in opt_res:
                energies = opt_res[ek]
                break
        else:
            raise ValueError(f"Could not find energies key in dict optimize() result: {opt_res.keys()}")

        for pk in ["params", "parameters", "final_params", "theta"]:
            if pk in opt_res:
                params = opt_res[pk]
                break
        else:
            raise ValueError(f"Could not find params key in dict optimize() result: {opt_res.keys()}")

        return energies, params

    # try attributes
    if hasattr(opt_res, "energies") and hasattr(opt_res, "params"):
        return opt_res.energies, opt_res.params

    raise ValueError(f"Unrecognized optimize() result type: {type(opt_res)}")


# --------------------------- Term parsing / pretty printing ---------------------------

def _term_label_from_string(s) -> str:
    """
    Label a term by pauli content.
    Convention (based on your codebase):
      - Z-only multi-qubit -> "star"
      - X-only multi-qubit -> "plaquette"
      - single-qubit X or Z -> "field"
      - anything else -> "other"
    Here s is an int-array-like encoding used by tensorcircuit's PauliStringSum2COO.
    Your previous script used integers with 0=I, 1=X, 2=Y, 3=Z.
    """
    s_arr = np.array(s, dtype=int)
    non_id = s_arr[s_arr != 0]
    if non_id.size == 0:
        return "other"
    uniq = set(non_id.tolist())

    if uniq == {3}:  # all Z
        return "field" if non_id.size == 1 else "star"
    if uniq == {1}:  # all X
        return "field" if non_id.size == 1 else "plaquette"
    return "other"


def _pauli_string_pretty(s) -> str:
    """Human-readable compact label like ZIZX... (left-to-right in your internal order)."""
    m = {0: "I", 1: "X", 2: "Y", 3: "Z"}
    s_arr = np.array(s, dtype=int)
    return "".join(m[int(x)] for x in s_arr)


def plot_grouped_contribs_and_percentages(hs, contribs, labels, outdir, tag, use_absolute_for_percent=True):
    """
    hs:        (Nh,) array of h values
    contribs:  (Nh, n_terms) per-term contributions E_k(h) = w_k(h) * <P_k>
    labels:    (n_terms,) array of 'star'/'plaquette'/'field'/'other'
    """

    families = ["star", "plaquette", "field"]

    # Grouped sums per h
    grouped = {}
    for fam in families:
        idx = np.where(labels == fam)[0]
        grouped[fam] = contribs[:, idx].sum(axis=1) if idx.size else np.zeros_like(hs)

    total_energy = contribs.sum(axis=1)

    # ---- Plot 1: absolute grouped contributions vs h (signed energies) ----
    plt.figure(figsize=(8.2, 4.6))
    for fam in families:
        plt.plot(hs, grouped[fam], label=fam)
    plt.plot(hs, total_energy, label="total", linestyle="--")
    plt.xlabel("h")
    plt.ylabel("Energy contribution")
    plt.title(f"Grouped energy contributions vs h ({tag})")
    plt.legend(loc="best")

    fname1 = os.path.join(outdir, f"{tag}_grouped_contribs.png")
    plt.savefig(fname1, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname1}")

    # ---- Plot 2: percentage contribution vs h ----
    plt.figure(figsize=(8.2, 4.6))

    if use_absolute_for_percent:
        # magnitude-based percentages (robust even if total energy crosses 0)
        denom = np.sum(np.abs(contribs), axis=1)
        denom = np.where(denom == 0, np.nan, denom)  # avoid divide-by-zero
        for fam in families:
            idx = np.where(labels == fam)[0]
            num = np.sum(np.abs(contribs[:, idx]), axis=1) if idx.size else np.zeros_like(hs)
            pct = 100.0 * num / denom
            plt.plot(hs, pct, label=fam)
        plt.ylabel("Percent of total |energy| (%)")
        title_suffix = " (by |E_k|)"
    else:
        # signed percentages relative to total energy sum (can blow up if total ~ 0)
        denom = total_energy
        denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
        for fam in families:
            pct = 100.0 * grouped[fam] / denom
            plt.plot(hs, pct, label=fam)
        plt.ylabel("Percent of total energy (%)")
        title_suffix = " (signed / total E)"

    plt.xlabel("h")
    plt.ylim(0, 100)
    plt.title(f"Grouped percentage contributions vs h ({tag}){title_suffix}")
    plt.legend(loc="best")

    fname2 = os.path.join(outdir, f"{tag}_grouped_percentages.png")
    plt.savefig(fname2, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname2}")


def plot_family_expectations_vs_h(hs, term_exps_by_h, labels, outdir, tag):
    """Plots mean <P> for field, star, and plaquette families vs h.

    Uses directly-evaluated <P_k> from `compute_term_contribs_for_h` (no division by weights),
    so the curves do not break when Hamiltonian weights go to zero.
    """
    families = ["field", "star", "plaquette"]

    plt.figure(figsize=(8.2, 4.6))
    for fam in families:
        idx = np.where(labels == fam)[0]
        if idx.size == 0:
            continue
        exp_fam = np.mean(term_exps_by_h[:, idx], axis=1)
        plt.plot(hs, exp_fam, marker="o", label=fam)

    plt.xlabel("h")
    plt.ylabel(r"$\langle P \rangle$")
    plt.title(f"Stabilizer expectations vs h ({tag})")
    plt.legend(loc="best")
    plt.ylim(-0.05, 1.05)

    fname = os.path.join(outdir, f"{tag}_family_expectations.png")
    plt.savefig(fname, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")


def plot_individual_family_expectations_vs_h(hs, term_exps_by_h, labels, strings, outdir, tag):
    """Plot every individual star and plaquette expectation vs h.

    This helps diagnose which stabilisers are drifting rather than only
    looking at the family average.
    """
    families = ["star", "plaquette"]

    for fam in families:
        idx = np.where(labels == fam)[0]
        if idx.size == 0:
            continue

        plt.figure(figsize=(9.0, 5.0))
        for j in idx:
            ps = _pauli_string_pretty(strings[j])
            plt.plot(hs, term_exps_by_h[:, j], marker="o", label=f"{j}:{ps}")

        plt.xlabel("h")
        plt.ylabel(r"$\langle P \rangle$")
        plt.title(f"Individual {fam} expectations vs h ({tag})")
        plt.ylim(-0.05, 1.05)
        plt.legend(loc="best", fontsize=7, ncols=2)

        fname = os.path.join(outdir, f"{tag}_individual_{fam}_expectations.png")
        plt.savefig(fname, dpi=220, bbox_inches="tight")
        plt.close()
        print(f"Saved: {fname}")


# --------------------------- Core computation ---------------------------

def compute_term_contribs_for_h(
    *,
    Lx=3,
    Ly=2,
    h=0.0,
    nlayers=2,
    howoften_toreset=7,
    trials=200,
    maxiter=301,
    howoften_tosave=50,
    learning_rate=1e-1,
):
    """
    For a given h:
      - optimize ansatz
      - build best circuit
      - compute contribution of each Hamiltonian term: w_k * <P_k>

    Returns:
      dict with keys:
        h, term_strings, weights, labels, term_contribs, best_E, best_idx, n_phys
    """
    # instantiate ansatz and optimize
    ansatz = ToricCodeAnsatz(
        Lx=Lx,
        Ly=Ly,
        nlayers=nlayers,
        howoften_toreset=howoften_toreset,
        h=h,
        trials=trials,
        maxiter=maxiter,
        howoften_tosave=howoften_tosave,
        learning_rate=learning_rate,
    )
    opt_res = ansatz.optimize()
    final_E, final_params = _unpack_optimize_result(opt_res)

    final_E = np.array(final_E, dtype=float).reshape(-1)
    best_idx = int(np.argmin(final_E))

    # params might be list/array; select best
    best_params = np.array(final_params)[best_idx]

    # build circuit
    qc = construct_dyn_circuit_toriccodelattice(
        best_params, Lx, Ly, nlayers, howoften_toreset
    )

    # Build full Hamiltonian term list (same as your previous approach)
    # Strings are the tensorcircuit encoding lists; weights are floats.
    strings, weights = ansatz.tc.hamiltonian_tc(1 - ansatz.h, ansatz.nancillas)
    pstrings, pweights = ansatz.tc.hamiltonian_tc_perturbation(ansatz.h, ansatz.nancillas)

    strings = list(strings) + list(pstrings)
    weights = np.concatenate(
        (np.array(weights, dtype=np.float64), np.array(pweights, dtype=np.float64))
    )

    labels = np.array([_term_label_from_string(s) for s in strings], dtype=object)

    # contribution per term: sparse_expectation includes the weight if op contains weight
    term_exps = np.zeros(len(weights), dtype=np.float64)
    term_contribs = np.zeros(len(weights), dtype=np.float64)

    for k, (s, w) in enumerate(zip(strings, weights)):
        # expectation <P_k> (independent of Hamiltonian weight)
        op_unit = qu.PauliStringSum2COO([s], np.array([1.0], dtype=np.float64))
        term_exps[k] = float(sparse_expectation(qc, op_unit))

        # contribution w_k * <P_k>
        term_contribs[k] = float(w) * term_exps[k]

    # sanity: total energy from sum of contributions
    total_from_terms = float(term_contribs.sum())

    return {
        "h": float(h),
        "term_strings": strings,
        "weights": weights,
        "labels": labels,
        "term_contribs": term_contribs,
        "best_E": float(final_E[best_idx]),
        "best_idx": best_idx,
        "total_from_terms": total_from_terms,
        "n_phys": int(ToricCode(Lx, Ly).num_qubits),
        "term_exps": term_exps,
    }


def sweep_h_and_plot(
    *,
    h_list,
    Lx=3,
    Ly=2,
    nlayers=2,
    howoften_toreset=7,
    trials=200,
    maxiter=301,
    howoften_tosave=50,
    learning_rate=1e-1,
    topk_varying_terms=12,
):
    """
    Sweeps h, computes per-term contributions, and saves plots.
    """
    results = []
    for h in h_list:
        print(f"\n=== h = {h:.3f} ===")
        out = compute_term_contribs_for_h(
            Lx=Lx,
            Ly=Ly,
            h=float(h),
            nlayers=nlayers,
            howoften_toreset=howoften_toreset,
            trials=trials,
            maxiter=maxiter,
            howoften_tosave=howoften_tosave,
            learning_rate=learning_rate,
        )

        # quick diagnostics
        print(f"best_E (from optimizer):     {out['best_E']:.8f}")
        print(f"sum(term_contribs):          {out['total_from_terms']:.8f}")
        print(f"abs diff:                    {abs(out['best_E'] - out['total_from_terms']):.3e}")
        results.append(out)

    hs = np.array([r["h"] for r in results], dtype=float)

    # term ordering assumed consistent across h
    labels = results[0]["labels"]
    strings = results[0]["term_strings"]
    weights0 = results[0]["weights"]
    n_terms = len(labels)

    contribs = np.stack([r["term_contribs"] for r in results], axis=0)  # (Nh, n_terms)
    weights_by_h = np.stack([r["weights"] for r in results], axis=0)  # (Nh, n_terms)
    term_exps_by_h = np.stack([r["term_exps"] for r in results], axis=0)  # (Nh, n_terms)

    # output dir
    outdir = os.path.join(REPO_ROOT, "outputs", "debug_term_contributions")
    os.makedirs(outdir, exist_ok=True)

    tag = f"Lx{Lx}_Ly{Ly}"
    base = os.path.join(outdir, tag)

    # ---------------- Plot 1: stacked by family ----------------
    families = ["star", "plaquette", "field", "other"]
    fam_contribs = {}
    for fam in families:
        idx = np.where(labels == fam)[0]
        fam_contribs[fam] = contribs[:, idx].sum(axis=1) if idx.size else np.zeros_like(hs)

    plt.figure(figsize=(8.5, 4.8))
    bottom = np.zeros_like(hs)
    for fam in families:
        y = fam_contribs[fam]
        plt.fill_between(hs, bottom, bottom + y, alpha=0.65, label=fam)
        bottom = bottom + y

    plt.xlabel("h")
    plt.ylabel("Energy contribution (sum of terms)")
    plt.title(f"Energy-term contributions vs h ({tag})")
    plt.legend(loc="best")
    fname1 = base + "_stacked_family_contribs.png"
    plt.savefig(fname1, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {fname1}")

    # ---------------- Plot 2: per-term heatmap ----------------
    plt.figure(figsize=(9.0, 5.0))
    plt.imshow(
        contribs.T,  # (n_terms, Nh)
        aspect="auto",
        origin="lower",
        extent=[hs.min(), hs.max(), 0, n_terms],
    )
    plt.colorbar(label="Term contribution to energy")
    plt.xlabel("h")
    plt.ylabel("Term index")
    plt.title(f"Per-term energy contributions heatmap ({tag})")
    fname2 = base + "_heatmap_term_contribs.png"
    plt.savefig(fname2, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname2}")

    # ---------------- Plot 3: top-K varying terms ----------------
    if topk_varying_terms and topk_varying_terms > 0:
        variances = contribs.var(axis=0)
        topk = int(min(topk_varying_terms, n_terms))
        top_idx = np.argsort(variances)[::-1][:topk]

        plt.figure(figsize=(9.0, 5.0))
        for j in top_idx:
            lab = labels[j]
            ps = _pauli_string_pretty(strings[j])
            w = weights0[j]
            plt.plot(hs, contribs[:, j], label=f"{j}:{lab}:{ps} (w@h0={w:.3g})")

        plt.xlabel("h")
        plt.ylabel("Term contribution to energy")
        plt.title(f"Top-{topk} most varying term contributions ({tag})")
        plt.legend(fontsize=7, ncols=1, loc="best")
        fname3 = base + f"_top{topk}_varying_terms.png"
        plt.savefig(fname3, dpi=220, bbox_inches="tight")
        plt.close()
        print(f"Saved: {fname3}")

    # ---------------- Also save raw data ----------------
    npz_path = base + "_term_contribs_data.npz"
    # Store some lightweight metadata; strings are lists of lists (object) so store as repr
    np.savez(
        npz_path,
        hs=hs,
        contribs=contribs,
        labels=labels.astype(str),
        weights_at_first_h=weights0,
        term_strings_repr=np.array([repr(s) for s in strings], dtype=object),
    )
    print(f"Saved: {npz_path}")
    
    plot_grouped_contribs_and_percentages(
        hs=hs,
        contribs=contribs,
        labels=labels,
        outdir=outdir,
        tag=tag,
        use_absolute_for_percent=True,  # change to False if you want signed / total-E percentages
    )

    plot_family_expectations_vs_h(
        hs=hs,
        term_exps_by_h=term_exps_by_h,
        labels=labels,
        outdir=outdir,
        tag=tag,
    )

    plot_individual_family_expectations_vs_h(
        hs=hs,
        term_exps_by_h=term_exps_by_h,
        labels=labels,
        strings=strings,
        outdir=outdir,
        tag=tag,
    )

    return results


# --------------------------- Main ---------------------------

if __name__ == "__main__":
    # Choose your sweep
    h_list = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ..., 1.0

    # Match your usual settings (tweak as needed)
    sweep_h_and_plot(
        h_list=h_list,
        Lx=3,
        Ly=2,
        nlayers=1,
        howoften_toreset=7,
        trials=200,
        maxiter=301,
        howoften_tosave=50,
        learning_rate=1e-1,
        topk_varying_terms=12,
    )
    
