# %%
import os
import sys
import numpy as np

# make repo importable when running as a script
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# non-interactive backend for headless runs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import optax
import tensorcircuit as tc

tc.set_backend("jax")
jax.config.update("jax_enable_x64", True)

from qiskit.quantum_info import SparsePauliOp

from src.utilities.generate_toric_code_hamiltonian import ToricCode
from src.probabilistic_resets.generate_ansatz import (
    construct_dyn_circuit_toriccodelattice_prob_resets,
    get_nparams_dyn_circuit_toriccodelattice_prob_resets,
)

# ============================================================
# Global simulation parameters
# ============================================================
Lx = 3
Ly = 2
nlayers = 2
trials = 20
maxiter = 201
learning_rate = 1e-2
howoften_tosave = 10

# which system qubits to probabilistically reset
reset_direction = 1
reset_qubits = None   # leave as None to use reset_direction default

# field values to compare
h_list = [0.0, 0.12, 0.96]
colours = ["tab:orange", "tab:blue", "turquoise"]

outdir = os.environ.get("DPQC_OUTDIR", "plots")
os.makedirs(outdir, exist_ok=True)

tc_lattice = ToricCode(Lx, Ly)
nq = 2 * Lx * Ly - Lx - Ly

steps = np.arange(1 + maxiter // howoften_tosave) * howoften_tosave


# ============================================================
# Hamiltonian
# H = -(1-h) sum_v A_v -(1-h) sum_p B_p - h sum_j Z_j
# extended with identities on ancillas
# ============================================================
def perturbed_hamiltonian_prob_resets(Lx, Ly, h, nancillas=0, direction="Z"):
    tc_code = ToricCode(Lx, Ly)
    h0 = tc_code.hamiltonian(1 - h, nancillas=nancillas)

    field_terms = []
    for i in range(tc_code.num_qubits):
        if direction == "Z":
            field_terms.append(("Z", [i], h))
        elif direction == "X":
            field_terms.append(("X", [i], h))
        else:
            raise ValueError("direction must be 'Z' or 'X'")

    h0 -= SparsePauliOp.from_sparse_list(
        field_terms,
        num_qubits=tc_code.num_qubits + nancillas,
    )
    return h0


# ============================================================
# Energy from parameters
# ============================================================
def energy_from_params(params, h):
    circ = construct_dyn_circuit_toriccodelattice_prob_resets(
        params=params,
        Lx=Lx,
        Ly=Ly,
        nlayers=nlayers,
        reset_qubits=reset_qubits,
        reset_direction=reset_direction,
    )

    nparams = get_nparams_dyn_circuit_toriccodelattice_prob_resets(
        Lx=Lx,
        Ly=Ly,
        nlayers=nlayers,
        reset_qubits=reset_qubits,
        reset_direction=reset_direction,
    )

    # determine ancilla count from circuit size
    n_total_qubits = circ._nqubits
    nancillas = n_total_qubits - nq

    H = perturbed_hamiltonian_prob_resets(Lx, Ly, h, nancillas=nancillas, direction="Z")
    Hmat = jnp.asarray(H.to_matrix(sparse=False), dtype=jnp.complex128)

    state = circ.state()
    energy = jnp.real(jnp.vdot(state, Hmat @ state))
    return energy


energy_and_grad = jax.jit(jax.value_and_grad(energy_from_params))


# ============================================================
# Single run
# ============================================================
def run_single_trial(h, seed=0):
    nparams = get_nparams_dyn_circuit_toriccodelattice_prob_resets(
        Lx=Lx,
        Ly=Ly,
        nlayers=nlayers,
        reset_qubits=reset_qubits,
        reset_direction=reset_direction,
    )

    key = jax.random.PRNGKey(seed)
    params = 0.01 * jax.random.normal(key, shape=(nparams,), dtype=jnp.float64)

    opt = optax.adam(learning_rate)
    opt_state = opt.init(params)

    energy_history = []

    for step in range(maxiter + 1):
        if step % howoften_tosave == 0:
            E = energy_from_params(params, h)
            energy_history.append(float(E))

        if step == maxiter:
            break

        loss, grads = energy_and_grad(params, h)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    return np.array(energy_history)


# ============================================================
# Run all trials for a given h
# ============================================================
def run_for_h(h):
    all_E = []
    for t in range(trials):
        print(f"h={h} | trial {t+1}/{trials}")
        curve = run_single_trial(h, seed=t)
        all_E.append(curve)
    return np.array(all_E)


# ============================================================
# Plot training curves
# ============================================================
def plot_training_curves():
    results = {}
    for h in h_list:
        results[h] = run_for_h(h)

    plt.figure(figsize=(5.5, 4.2))

    for h, c in zip(h_list, colours):
        all_E = results[h]
        mean_E = all_E.mean(axis=0)
        std_E = all_E.std(axis=0)

        plt.plot(steps, mean_E / nq, color=c, label=rf"$h={h}$")
        plt.fill_between(
            steps,
            (mean_E - std_E) / nq,
            (mean_E + std_E) / nq,
            color=c,
            alpha=0.3,
        )

    plt.xlabel("Training steps")
    plt.ylabel("Energy density")
    plt.title("Training curves: probabilistic resets ansatz")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    fname = os.path.join(outdir, f"training_curve_prob_resets_Lx{Lx}_Ly{Ly}_nl{nlayers}.png")
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved plot to: {fname}")


if __name__ == "__main__":
    print("===== Python run parameters =====")
    print(f"Lx={Lx}, Ly={Ly}")
    print(f"nlayers={nlayers}")
    print(f"trials={trials}, maxiter={maxiter}")
    print(f"learning_rate={learning_rate}")
    print(f"howoften_tosave={howoften_tosave}")
    print(f"reset_direction={reset_direction}")
    print(f"reset_qubits={reset_qubits}")
    print(f"h_list={h_list}")
    print(f"outdir={outdir}")
    print("=================================")

    plot_training_curves()