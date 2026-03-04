# src/examples/debug_term_expectations.py

import os
import sys
import numpy as np

# Make repo importable when running as a script
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.find_gs import ToricCodeAnsatz
from src.utilities.generate_toric_code_hamiltonian import ToricCode
from src.utilities.generate_ansatz import construct_dyn_circuit_toriccodelattice

import tensorcircuit.quantum as qu

from tensorcircuit.templates.measurements import sparse_expectation

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def _unpack_optimize_result(opt_res):
    """
    Tries to handle different ToricCodeAnsatz.optimize() return signatures.

    Expected common patterns:
      (final_E, final_params, allenergies, allpurities)
      (final_E, final_purity, allenergies, allpurities)  # older/other
    """
    if not isinstance(opt_res, (tuple, list)) or len(opt_res) < 2:
        raise RuntimeError(f"Unexpected optimize() return: {type(opt_res)} {opt_res}")

    final_E = np.array(opt_res[0])

    second = np.array(opt_res[1])
    # Heuristic: params typically have ndim >= 2 (trials, nparams)
    # purity typically ndim == 1 and values in [0,1]
    if second.ndim >= 2:
        final_params = second
        return final_E, final_params
    else:
        # No params returned; we can't reconstruct the best circuit safely.
        raise RuntimeError(
            "optimize() did not appear to return final parameters. "
            "Please update ToricCodeAnsatz.optimize() to return (final_E, final_params, ...)."
        )


# Helper to robustly unpack optimize() histories
def _unpack_optimize_history(opt_res):
    """Return (allenergies, allpurities) if present, else (None, None)."""
    if not isinstance(opt_res, (tuple, list)):
        return None, None
    # Common signature: (final_E, final_params, allenergies, allpurities)
    if len(opt_res) >= 3:
        allenergies = opt_res[2]
    else:
        allenergies = None
    allpurities = opt_res[3] if len(opt_res) >= 4 else None
    return allenergies, allpurities


def diagnose_one_h(
    *,
    Lx=2,
    Ly=2,
    h=1.0,
    nlayers=1,
    howoften_toreset=7,
    trials=200,
    maxiter=300,
    howoften_tosave=50,
    learning_rate=1e-1,
    topk=12,
):
    print("\n==============================")
    print("Diagnose DPQC term expectations")
    tc_tmp = ToricCode(Lx, Ly)
    print(f"Lx={Lx}, Ly={Ly}, n={tc_tmp.num_qubits}")
    print(f"h={h}, nlayers={nlayers}, reset={howoften_toreset}")
    print(f"trials={trials}, maxiter={maxiter}, lr={learning_rate}")
    print("==============================\n")

    ansatz = ToricCodeAnsatz(Lx=Lx,Ly=Ly,nlayers=nlayers,howoften_toreset=howoften_toreset,h=h,trials=trials,maxiter=maxiter,howoften_tosave=howoften_tosave,learning_rate=learning_rate)

    opt_res = ansatz.optimize()
    final_E, final_params = _unpack_optimize_result(opt_res)
    

    best_idx = int(np.argmin(final_E))
    best_E = float(final_E[best_idx])
    best_params = np.array(final_params)[best_idx]

    # Build best circuit
    qc = construct_dyn_circuit_toriccodelattice(best_params,Lx,Ly,nlayers,howoften_toreset)

    # Build the exact same term list as the ansatz cost
    strings, weights = ansatz.tc.hamiltonian_tc(1 - ansatz.h, ansatz.nancillas)
    pstrings, pweights = ansatz.tc.hamiltonian_tc_perturbation(ansatz.h, ansatz.nancillas)
    strings = list(strings) + list(pstrings)
    weights = np.concatenate((np.array(weights, dtype=np.float64), np.array(pweights, dtype=np.float64)))
    
    

    # Label terms by inspecting the TC "structure" entries.
    # Convention used by this repo's TC structures is typically:
    #   0 = I, 1 = X, 2 = Y, 3 = Z
    # We classify:
    #   - multi-qubit all-Z strings as "star" (Z-type stabilizers)
    #   - multi-qubit all-X strings as "plaquette" (X-type stabilizers)
    #   - single-qubit Z strings as "field" (local Z field)
    #   - anything else as "other" (useful for catching unexpected terms)
    def _pauli_string_pretty(s) -> str:
        """
        Convert a Pauli-string encoding (0=I,1=X,2=Y,3=Z)
        into a readable string like 'ZZZZ' or 'XIXI'.
        """
        mapping = {0: 'I', 1: 'X', 2: 'Y', 3: 'Z'}
        return ''.join(mapping.get(int(x), '?') for x in s)

    def _term_label_from_string(s) -> str:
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

    print("\nHamiltonian Terms and weights")
    for i in range(len(strings)):
        print(f"Type: {_term_label_from_string(strings[i])}, Term: {_pauli_string_pretty(strings[i])}, Weight: {weights[i]}")

    term_exps = np.zeros(len(weights), dtype=np.float64)
    term_contribs = np.zeros(len(weights), dtype=np.float64)

    for k, (s, w) in enumerate(zip(strings, weights)):
        op1 = qu.PauliStringSum2COO([s], np.array([w], dtype=np.float64))
        Ek = float(sparse_expectation(qc, op1))  # includes weight
        term_contribs[k] = Ek
        term_exps[k] = Ek / w if abs(w) > 1e-12 else np.nan

    sum_terms = float(np.sum(term_contribs))

    print("----- Best trial summary -----")
    print(f"best_idx: {best_idx}")
    print(f"best reported energy: {best_E:.12f}")
    print(f"sum of per-term contributions: {sum_terms:.12f}")
    print(f"|difference|: {abs(best_E - sum_terms):.3e}")
    print("------------------------------\n")

    """    # Ignore zero-weight terms (e.g. when h=0, all field terms have weight 0)
    nonzero = np.where(np.abs(weights) > 1e-12)[0]
    offenders = nonzero[np.argsort(np.abs(1.0 - term_exps[nonzero]))[::-1]]
    topk = min(topk, len(offenders))

    print(f"h = {h}")
    print("  type      | stabilizer |   <P>        | weight ")
    for j in offenders[:topk]:
        pretty = _pauli_string_pretty(strings[int(j)])
        print(
            f" {_term_label_from_string(strings[int(j)]):9s} | {pretty:>8s} | {term_exps[j]: .8f} | {weights[j]: .8f} "
        )"""

    # Print ALL terms (including zero-weight ones)
    print(f"h = {h}")
    print("  type      | stabilizer |   <P>        | weight ")
    for j in range(len(weights)):
        pretty = _pauli_string_pretty(strings[int(j)])
        print(f" {_term_label_from_string(strings[int(j)]):9s} | {pretty:>8s} | {term_exps[j]: .8f} | {weights[j]: .8f} ")

        # Also print a quick summary of averages per term family (label-based)
        labels = np.array([_term_label_from_string(s) for s in strings], dtype=object)

        def _avg_label(lbl: str) -> float:
            idx = np.where((labels == lbl) & (np.abs(weights) > 1e-12))[0]
            if len(idx) == 0:
                return float('nan')
            return float(np.mean(term_exps[idx]))
        
    print("\nAverage <P> by family (nonzero weights only):")
    print(f"  stars:     {_avg_label('star'): .6f}")
    print(f"  plaquettes:{_avg_label('plaquette'): .6f}")
    print(f"  fields:    {_avg_label('field'): .6f}")
    other_idx = np.where((labels == 'other') & (np.abs(weights) > 1e-12))[0]
    if len(other_idx) > 0:
        print(f"  other:     {float(np.mean(term_exps[other_idx])): .6f}  (count={len(other_idx)})")

    print("\nTip: if at h=0 you see most <P>~+1 but one term near 0 or negative, that's usually the plaquette not being learned.")

    # ---- Plot training curve (energy density vs training step) ----
    allenergies, _allpurities = _unpack_optimize_history(opt_res)

    # allenergies is expected to be either:
    #   - list/array with shape (nsaves, trials)
    #   - list/array with shape (trials, nsaves)
    # We handle both.
    if allenergies is not None:
        ae = np.array(allenergies)
        if ae.ndim == 2:
            # Try to infer orientation
            if ae.shape[1] == trials:
                # (nsaves, trials)
                e_hist = ae[:, best_idx]
            elif ae.shape[0] == trials:
                # (trials, nsaves)
                e_hist = ae[best_idx, :]
            else:
                # Fallback: assume first axis is time
                e_hist = ae[:, best_idx] if best_idx < ae.shape[1] else ae[best_idx, :]

            # Convert to energy density per physical qubit
            n_phys = tc_tmp.num_qubits
            e_dens = e_hist / float(n_phys)

            # X-axis: saved iteration indices
            # If energies were saved every `howoften_tosave`, then the k-th point corresponds to k*howoften_tosave.
            steps = np.arange(len(e_dens)) * int(howoften_tosave)

            plt.figure()
            plt.plot(steps, e_dens)
            plt.xlabel("Training step")
            plt.ylabel("Energy density (E / n_phys)")
            plt.title(f"Training curve: Lx={Lx}, Ly={Ly}, h={h}, nlayers={nlayers}, reset={howoften_toreset}\n(best trial {best_idx})")

            outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "outputs", "debug_training_curves")
            os.makedirs(outdir, exist_ok=True)
            h_str = str(h).replace('.', 'p')
            fname = os.path.join(outdir, f"traincurve_Lx{Lx}_Ly{Ly}_h{h_str}_nl{nlayers}_reset{howoften_toreset}_best{best_idx}.png")
            plt.savefig(fname, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Saved training curve to: {fname}")
        else:
            print("Note: allenergies returned by optimize() was not 2D; skipping training-curve plot.")
    else:
        print("Note: optimize() did not return allenergies; skipping training-curve plot.")

    return {
        "best_idx": best_idx,
        "best_E": best_E,
        "sum_terms": sum_terms,
        "term_exps": term_exps,
        "term_contribs": term_contribs,
        "weights": weights,
    }


if __name__ == "__main__":
    # Start with the case you care about:
    # 2x2 (4 qubits), and check h=0 first.
    diagnose_one_h(
        Lx=4,
        Ly=2,
        h=0.4,
        nlayers=2,
        howoften_toreset=7,
        trials=200,
        maxiter=301,
        learning_rate=1e-1,
        topk=12,
    )