# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Find ground state for Toric Code Hamiltonian using the dynamic parameterized quantum circuit ansatz."""

from src.utilities.generate_toric_code_hamiltonian import *
from src.utilities.generate_ansatz import *
from src.find_gs import *

# Define system parameters
Lx = 2
Ly = 2
nlayers = 2
howoften_toreset = 1
howoften_tosave = 10
tc_ = ToricCode(Lx,Ly)
h = 1
trials = 10000
maxiter = 401
learning_rate = 1e-2
sparse = True

if __name__ == "__main__":
    ansatz = ToricCodeAnsatz(Lx, Ly,nlayers,howoften_toreset,h,trials,maxiter,howoften_tosave,use_prob_resets=True)
    values = ansatz.get_initial_costs()
    final_energies, final_parameters, all_energy_values, all_purity_values = ansatz.optimize()

    print('final energies ', final_energies)
    # print('final purities ', all_purity_values[:,-1])
    print(jnp.mean(values),jnp.var(values))

    # Comparing sparse vs. local
    # trials = 20
    # ansatz = ToricCodeAnsatz(Lx, Ly, nlayers, howoften_toreset, h, trials, maxiter, howoften_tosave,sparse=True)
    # ansatz2 = ToricCodeAnsatz(Lx, Ly, nlayers, howoften_toreset, h, trials, maxiter, howoften_tosave,sparse=False)
    # # compute both energies for the same parameters
    # e_sparse = np.zeros(trials)
    # e_local = np.zeros(trials)
    # for _ in range(trials):
    #     params = ansatz.initparams[_]  # shape (1, nparams)
    #     # params = jnp.zeros_like(params)
    #     e_sparse[_] = ansatz.energy_from_params(params)   # uses self.fullham
    #     e_local[_]  = ansatz2.energy_from_params(params)

    # print("Sparse :", e_sparse, "Mean: ", jnp.mean(e_sparse), "Variance: ", jnp.var(e_sparse))
    # print("Local :", e_local, "Mean: ", jnp.mean(e_local), "Variance: ", jnp.var(e_local))
    # print("Difference :", e_sparse - e_local)
