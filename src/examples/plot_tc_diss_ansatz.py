# %%
import os
import sys
import numpy as np

# make repo importable when running as a script
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import jax
import jax.numpy as jnp
import optax

# use non-interactive backend for headless environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorcircuit as tc
tc.set_backend("jax")
jax.config.update("jax_enable_x64", True)

from src.probabilistic_resets.generate_ansatz import construct_dissipative_ansatz_genresets


# ============================================================
# Basic settings
# ============================================================
n = 4                  # must be even for construct_dissipative_ansatz_genresets
nlayers = 2
trials = 10
max_steps = 200
learning_rate = 1e-2
howoften_tosave = 10

h_list = [0.0, 0.5, 1.0]
colours = ["tab:orange", "tab:blue", "tab:green"]

outdir = os.environ.get("DPQC_OUTDIR", "plots")
os.makedirs(outdir, exist_ok=True)


# ============================================================
# Hamiltonian helpers: 1D transverse-field Ising model
# H = -(1-h) sum Z_i Z_{i+1} - h sum X_i
# open boundary conditions
# ============================================================
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def kron_n(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def single_site_op(op, site, nqubits):
    ops = [I2] * nqubits
    ops[site] = op
    return kron_n(ops)


def two_site_op(op1, i, op2, j, nqubits):
    ops = [I2] * nqubits
    ops[i] = op1
    ops[j] = op2
    return kron_n(ops)


def tfim_hamiltonian(nqubits, h):
    H = np.zeros((2**nqubits, 2**nqubits), dtype=np.complex128)

    # ZZ terms
    for i in range(nqubits - 1):
        H -= (1.0 - h) * two_site_op(Z, i, Z, i + 1, nqubits)

    # X field terms
    for i in range(nqubits):
        H -= h * single_site_op(X, i, nqubits)

    return jnp.array(H)


# ============================================================
# Partial trace over ancillas
# Keep first n system qubits, trace out the rest
# ============================================================
def reduced_density_matrix_system(state, n_system, n_total):
    """
    state: shape (2**n_total,)
    returns rho_sys: shape (2**n_system, 2**n_system)
    """
    n_env = n_total - n_system
    psi = jnp.reshape(state, (2**n_system, 2**n_env))
    rho_sys = psi @ jnp.conjugate(psi.T)
    return rho_sys


# ============================================================
# Parameter count from construct_dissipative_ansatz_genresets
# ============================================================
def num_params_dissipative_genresets(n, nlayers):
    n_resets = nlayers * (n - 1)
    return int((nlayers + 0.5) * n * 15 + 3 * n_resets)


# ============================================================
# Loss / energy
# ============================================================
def energy_from_params(params, H_sys):
    """
    Build full circuit, trace out ancillas, evaluate system energy.
    """
    c = construct_dissipative_ansatz_genresets(n=n, nlayers=nlayers, param=params)
    state = c.state()

    n_resets = nlayers * (n - 1)
    n_total = n + 2 * n_resets

    rho_sys = reduced_density_matrix_system(state, n_system=n, n_total=n_total)
    energy = jnp.real(jnp.trace(rho_sys @ H_sys))
    return energy


energy_and_grad = jax.jit(jax.value_and_grad(energy_from_params))


# ============================================================
# Single training run
# ============================================================
def run_single_trial(h, seed):
    H_sys = tfim_hamiltonian(n, h)

    nparams = num_params_dissipative_genresets(n, nlayers)
    key = jax.random.PRNGKey(seed)
    params = 0.1 * jax.random.normal(key, shape=(nparams,), dtype=jnp.float64)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    saved_energies = []

    for step in range(max_steps + 1):
        if step % howoften_tosave == 0:
            E = energy_from_params(params, H_sys)
            saved_energies.append(float(E))

        if step == max_steps:
            break

        loss, grads = energy_and_grad(params, H_sys)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    return np.array(saved_energies)


# ============================================================
# Run all trials for one h
# ============================================================
def run_for_h(h):
    all_E = []
    for trial in range(trials):
        print(f"h={h:.3f} | trial {trial+1}/{trials}")
        E_curve = run_single_trial(h, seed=trial)
        all_E.append(E_curve)
    return np.array(all_E)   # shape: (trials, n_snapshots)


# ============================================================
# Plot
# ============================================================
def plot_training_curves():
    results = {}
    for h in h_list:
        results[h] = run_for_h(h)

    steps = np.arange(1 + max_steps // howoften_tosave) * howoften_tosave

    plt.figure(figsize=(6, 4.5))

    for h, c in zip(h_list, colours):
        all_E = results[h]
        mean_E = all_E.mean(axis=0)
        std_E = all_E.std(axis=0)

        plt.plot(steps, mean_E, color=c, label=rf"$h={h}$")
        plt.fill_between(
            steps,
            mean_E - std_E,
            mean_E + std_E,
            color=c,
            alpha=0.25,
        )

    plt.xlabel("Training steps")
    plt.ylabel("Energy")
    plt.title(f"Training curves with construct_dissipative_ansatz_genresets\nn={n}, nlayers={nlayers}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    fname = os.path.join(outdir, f"dissipative_genresets_training_curves_n{n}_L{nlayers}.png")
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved plot to: {fname}")


if __name__ == "__main__":
    print("===== Python run parameters =====")
    print(f"n={n}")
    print(f"nlayers={nlayers}")
    print(f"trials={trials}")
    print(f"max_steps={max_steps}")
    print(f"learning_rate={learning_rate}")
    print(f"h_list={h_list}")
    print(f"outdir={outdir}")
    print("=================================")

    plot_training_curves()