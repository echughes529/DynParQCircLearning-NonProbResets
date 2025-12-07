# %%
# for running modules in VS Code interactive mode
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from src.utilities.generate_toric_code_hamiltonian import ToricCode
from src.find_gs import ToricCodeAnsatz

# global simulation parameters 
Lx = 3
Ly = 2
nlayers = 2
howoften_toreset = 10
howoften_tosave = 10
trials = 10          
maxiter = 501
learning_rate = 1e-2

tc_ = ToricCode(Lx, Ly)
n_qubits = tc_.num_qubits   

# very rough- just guessing from graph
E_dens_ref_dict = {
    0.0: -1.05,
    0.12: -1.00,
    0.96: -1.00,
}

def run_for_h(h):
    ansatz = ToricCodeAnsatz(Lx=Lx, Ly=Ly, nlayers=nlayers, howoften_toreset=howoften_toreset, h=h, trials=trials, maxiter=maxiter, howoften_tosave=howoften_tosave, learning_rate=learning_rate)
    final_E, final_purity, all_E, all_P = ansatz.optimize()
    return all_E, all_P


if __name__ == "__main__":
    h_list = [0.0, 0.12, 0.96]
    colours = ["tab:orange", "tab:blue", "turquoise"]

    # common x-axis for all curves
    n_snapshots = 1 + maxiter // howoften_tosave
    steps = np.arange(n_snapshots) * howoften_tosave

    # run simulation for each h 
    results = {}
    for h in h_list:
        all_E, all_P = run_for_h(h)
        results[h] = (all_E, all_P)

    # figure 1: energy 
    plt.figure(figsize=(5, 4))
    for h, c in zip(h_list, colours):
        all_E, _ = results[h]      # all_E shape: (trials, n_snapshots)

        # average E and std for each step across the different trials
        mean_E = all_E.mean(axis=0)
        std_E = all_E.std(axis=0)

        # energy density difference
        E_dens_ref = E_dens_ref_dict[h]
        mean_E_dens_diff = (mean_E / n_qubits) - E_dens_ref
        std_E_dens_diff = std_E / n_qubits

        label = rf"$h = {h}$"

        plt.plot(steps, mean_E_dens_diff, color=c, label=label)
        plt.fill_between(steps,mean_E_dens_diff - std_E_dens_diff,mean_E_dens_diff + std_E_dens_diff,color=c,alpha=0.3)

    plt.xlabel("Training steps")
    plt.ylabel("(E - E_GS)/n")
    plt.title(f"Energy density difference, resets applied every {howoften_toreset} layers")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
"""
    # figure 2: purity 
    plt.figure(figsize=(5, 4))
    for h, c in zip(h_list, colours):
        _, all_P = results[h]      # all_P shape: (trials, n_snapshots)

        mean_P = all_P.mean(axis=0)
        std_P = all_P.std(axis=0)

        label = rf"$h = {h}$"

        plt.plot(steps, mean_P, color=c, label=label)
        plt.fill_between(steps,mean_P - std_P,mean_P + std_P,color=c,alpha=0.3)

    plt.xlabel("Training steps")
    plt.ylabel("Purity")
    plt.ylim(0,1.1)
    plt.title("State purity during training")
    plt.legend()
    plt.tight_layout()
    plt.show()
"""
# %%
