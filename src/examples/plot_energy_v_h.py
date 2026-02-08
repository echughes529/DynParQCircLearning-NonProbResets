# %%
# For running modules in VS Code interactive mode
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np

# use a non-interactive backend for headless environments (e.g. Eddie)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utilities.generate_toric_code_hamiltonian import ToricCode, construct_dyn_circuit_toriccodelattice
from src.find_gs import ToricCodeAnsatz


# -----------------------
# Global simulation parameters
# -----------------------
Lx = 2
Ly = 2
nlayers = 2
howoften_tosave = 10
trials = 200
maxiter = 301
learning_rate = 0.1
howoften_toreset = 7

# Output directory (can be overridden by Eddie/Grid Engine job scripts)
# e.g. export DPQC_OUTDIR="logs/<run>/plots"
outdir = os.environ.get("DPQC_OUTDIR", "plots")

# System size
_tc = ToricCode(Lx, Ly)
n_qubits = _tc.num_qubits

# Scan values
h_list = np.linspace(0,1,3)

def run_for_h(
    h: float,
    *,
    howoften_toreset_: int | None = howoften_toreset,
    learning_rate_: float = learning_rate,
    nlayers_: int = nlayers,
):
    """Run the optimisation for a single value of h.

    Parameters
    ----------
    h:
        Transverse field strength.
    howoften_toreset_:
        Reset frequency for this run.
    learning_rate_:
        Optimiser learning rate for this run.
    nlayers_:
        Number of layers. If None, ToricCodeAnsatz uses its internal default.

    Returns
    -------
    final_E : np.ndarray
        Shape (trials,). Final energy at the end of optimisation for each trial.
    final_purity : np.ndarray
        Shape (trials,). Final purity for each trial.
    """

    ansatz = ToricCodeAnsatz(
        Lx=Lx,
        Ly=Ly,
        nlayers=nlayers_,
        howoften_toreset=howoften_toreset_,
        h=h,
        trials=trials,
        maxiter=maxiter,
        howoften_tosave=howoften_tosave,
        learning_rate=learning_rate_,
    )

    final_E, final_purity, _, _ = ansatz.optimize()
    return final_E, final_purity


def compute_E_vs_h(
    h_values,
    *,
    howoften_toreset_: int | None = howoften_toreset,
    learning_rate_: float = learning_rate,
    nlayers_: int = nlayers,
):
    """Compute mean energy density (and spread) vs h.

    Returns
    -------
    hs : np.ndarray
        Sorted h values.
    mean_E_dens : np.ndarray
        Mean energy density (E / n_qubits) for each h.
    err_E_dens : np.ndarray
        Error bar for each h (std / sqrt(trials)) in energy density units.
    std_E_dens : np.ndarray
        Standard deviation (std) in energy density units.
    """

    hs = np.array(sorted(h_values), dtype=float)
    mean_E_dens = np.empty_like(hs)
    err_E_dens = np.empty_like(hs)
    std_E_dens = np.empty_like(hs)

    for i, h in enumerate(hs):
        final_E, _ = run_for_h(
            float(h),
            howoften_toreset_=howoften_toreset_,
            learning_rate_=learning_rate_,
            nlayers_=nlayers_,
        )

        mean_E = float(np.mean(final_E))
        std_E = float(np.std(final_E))

        mean_E_dens[i] = mean_E / n_qubits
        std_E_dens[i] = std_E / n_qubits

        # Standard error of the mean (SEM)
        err_E_dens[i] = (std_E / np.sqrt(len(final_E))) / n_qubits

    return hs, mean_E_dens, err_E_dens, std_E_dens


def plot_E_vs_h(
    h_values=None,
    *,
    howoften_toreset_: int | None = howoften_toreset,
    learning_rate_: float = learning_rate,
    nlayers_: int = nlayers,
    errorbars: str = "sem",  # "sem" or "std" or "none"
    show: bool = True,
    outdir_: str | None = None,
):
    """Plot mean energy density vs h.

    Parameters
    ----------
    errorbars:
        "sem" plots std/sqrt(trials), "std" plots std, "none" plots no errorbars.
    """

    if h_values is None:
        h_values = h_list

    hs, mean_E_dens, err_E_dens, std_E_dens = compute_E_vs_h(
        h_values,
        howoften_toreset_=howoften_toreset_,
        learning_rate_=learning_rate_,
        nlayers_=nlayers_,
    )

    plt.figure(figsize=(5, 4))

    if errorbars == "none":
        plt.scatter(hs, mean_E_dens)
    else:
        yerr = err_E_dens if errorbars == "sem" else std_E_dens
        plt.errorbar(hs, mean_E_dens, yerr=yerr, fmt="o", capsize=3)

    plt.xlabel("h")
    plt.ylabel("E / n")
    title_bits = []
    title_bits.append(f"nlayers={nlayers_}")
    if howoften_toreset_ is not None:
        title_bits.append(f"reset={howoften_toreset_}")
    title_bits.append(f"lr={learning_rate_}")
    plt.title("Energy density vs h" + (" (" + ", ".join(title_bits) + ")" if title_bits else ""))
    plt.grid(visible=True, which="both", linestyle="--")
    plt.tight_layout()

    # Save figure (default behaviour on Eddie via DPQC_OUTDIR)
    outdir_use = outdir if outdir_ is None else outdir_
    os.makedirs(outdir_use, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    #parts = ["energy_density_vs_h", f"Lx{Lx}", f"Ly{Ly}", f"nl{nlayers_}"]
    parts = ['tidying_up_gen_ansatz_2']
    if howoften_toreset_ is not None:
        parts.append(f"reset{howoften_toreset_}")
    parts.append(f"lr{learning_rate_}")
    parts.append(ts)
    fname = "_".join(parts) + ".png"

    save_path = os.path.join(outdir_use, fname)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved plot to: {save_path}")

    if show:
        plt.show()

    return hs, mean_E_dens, err_E_dens, std_E_dens




if __name__ == "__main__":
    print("===== Python run parameters =====")
    print(f"Lx={Lx}, Ly={Ly}")
    print(f"nlayers={nlayers}")
    print(f"howoften_toreset={howoften_toreset}")
    print(f"learning_rate={learning_rate}")
    print(f"trials={trials}, maxiter={maxiter}")
    print(f"outdir={outdir}")
    print("=================================")

    # On Eddie (when DPQC_OUTDIR is set), don't try to pop up a window.
    show = ("DPQC_OUTDIR" not in os.environ)
    plot_E_vs_h(errorbars="sem", show=show)
