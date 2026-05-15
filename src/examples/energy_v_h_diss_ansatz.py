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

import jax
import jax.numpy as jnp
import tensorcircuit as tc
from scipy.optimize import minimize
from qiskit.quantum_info import SparsePauliOp

from src.utilities.generate_toric_code_hamiltonian import ToricCode
from src.probabilistic_resets.generate_ansatz import construct_dissipative_ansatz_genresets

jax.config.update("jax_enable_x64", True)
K = tc.set_backend("jax")


# -----------------------
# Global simulation parameters
# -----------------------
Lx = 2
Ly = 2
nlayers = 2
trials = 20
maxiter = 301
learning_rate = 0.1

# Output directory (can be overridden by Eddie/Grid Engine job scripts)
# e.g. export DPQC_OUTDIR="logs/<run>/plots"
outdir = os.environ.get("DPQC_OUTDIR", "plots")

# System size from toric code geometry
_tc = ToricCode(Lx, Ly)
n_qubits = _tc.num_qubits

if n_qubits % 2 != 0:
    raise ValueError(
        f"construct_dissipative_ansatz_genresets requires an even number of qubits, got n={n_qubits}"
    )

# Scan values
h_list = np.linspace(0, 1, 5)


# -----------------------
# Hamiltonian helpers
# -----------------------
def build_perturbed_toric_hamiltonian_matrix(Lx, Ly, h, nancillas=0, direction="Z"):
    """
    Build dense matrix for
        H = -(1-h) sum_v A_v -(1-h) sum_p B_p - h sum_j sigma_j^(direction)
    acting on the system qubits plus optional ancillas.

    This version uses the ToricCode.hamiltonian(...) helper directly,
    so it does not rely on methods like all_stars()/stars().
    """
    tc_lattice = ToricCode(Lx, Ly)

    H = tc_lattice.hamiltonian(1 - h, nancillas)

    field_terms = [(direction, [i], h) for i in range(tc_lattice.num_qubits)]
    H -= SparsePauliOp.from_sparse_list(
        field_terms,
        num_qubits=tc_lattice.num_qubits + nancillas,
    )

    return jnp.asarray(H.to_matrix(), dtype=jnp.complex128)


# -----------------------
# Ansatz / parameter helpers
# -----------------------
def num_params_dissipative_genresets(n, nlayers):
    n_resets = nlayers * (n - 1)
    return int((nlayers + 0.5) * n * 15 + 3 * n_resets)


def state_from_params(params, n, nlayers):
    # n and nlayers are ordinary Python integers here.
    c = construct_dissipative_ansatz_genresets(
        n=int(n),
        nlayers=int(nlayers),
        param=params,
    )
    return c.state()


def energy_from_params(params, Hmat, n, nlayers):
    psi = state_from_params(params, n, nlayers)
    return jnp.real(jnp.vdot(psi, Hmat @ psi))


energy_and_grad = jax.jit(
    jax.value_and_grad(energy_from_params),
    static_argnums=(2, 3),
)


# -----------------------
# Single optimisation run
# -----------------------
def optimise_one_trial(h, seed, *, nlayers_=nlayers, maxiter_=maxiter):
    nparams = num_params_dissipative_genresets(n_qubits, nlayers_)
    n_resets = nlayers_ * (n_qubits - 1)
    nancillas = 2 * n_resets
    Hmat = build_perturbed_toric_hamiltonian_matrix(Lx, Ly, h, nancillas=nancillas)

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(low=0.0, high=np.pi, size=nparams)

    def fun_and_grad(x):
        val, grad = energy_and_grad(
            jnp.asarray(x, dtype=jnp.float64),
            Hmat,
            int(n_qubits),
            int(nlayers_),
        )
        return float(val), np.asarray(grad, dtype=np.float64)

    result = minimize(
        fun=lambda x: fun_and_grad(x)[0],
        x0=x0,
        jac=lambda x: fun_and_grad(x)[1],
        method="L-BFGS-B",
        options={"maxiter": maxiter_},
    )

    final_E = result.fun
    return final_E


def run_for_h(h, *, nlayers_=nlayers):
    """
    Run optimisation for a single h over multiple random initialisations.
    Returns array of final energies of shape (trials,).
    """
    energies = np.empty(trials, dtype=float)
    for t in range(trials):
        energies[t] = optimise_one_trial(float(h), seed=t, nlayers_=nlayers_)
        print(f"h={h:.3f} trial={t+1}/{trials} final_E={energies[t]:.8f}")
    return energies


# -----------------------
# Scan and plotting
# -----------------------
def compute_E_vs_h(h_values, *, nlayers_=nlayers):
    hs = np.array(sorted(h_values), dtype=float)
    mean_E_dens = np.empty_like(hs)
    err_E_dens = np.empty_like(hs)
    std_E_dens = np.empty_like(hs)

    for i, h in enumerate(hs):
        final_E = run_for_h(float(h), nlayers_=nlayers_)

        mean_E = float(np.mean(final_E))
        std_E = float(np.std(final_E))

        mean_E_dens[i] = mean_E / n_qubits
        std_E_dens[i] = std_E / n_qubits
        err_E_dens[i] = (std_E / np.sqrt(len(final_E))) / n_qubits

    return hs, mean_E_dens, err_E_dens, std_E_dens


def plot_E_vs_h(
    h_values=None,
    *,
    nlayers_=nlayers,
    errorbars="sem",   # "sem" or "std" or "none"
    show=True,
    outdir_=None,
):
    if h_values is None:
        h_values = h_list

    hs, mean_E_dens, err_E_dens, std_E_dens = compute_E_vs_h(
        h_values,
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
    plt.title(f"Energy density vs h (genresets ansatz, nlayers={nlayers_})")
    plt.grid(visible=True, which="both", linestyle="--")
    plt.tight_layout()

    outdir_use = outdir if outdir_ is None else outdir_
    os.makedirs(outdir_use, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    fname = f"energy_density_vs_h_genresets_Lx{Lx}_Ly{Ly}_nl{nlayers_}_{ts}.png"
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
    print(f"n_qubits={n_qubits}")
    print(f"n_resets={nlayers * (n_qubits - 1)}")
    print(f"nancillas={2 * nlayers * (n_qubits - 1)}")
    print(f"nlayers={nlayers}")
    print(f"trials={trials}, maxiter={maxiter}")
    print(f"outdir={outdir}")
    print("=================================")

    show = ("DPQC_OUTDIR" not in os.environ)
    plot_E_vs_h(errorbars="sem", show=show)