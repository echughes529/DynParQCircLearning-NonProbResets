import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from src.utilities.generate_toric_code_hamiltonian import ToricCode, perturbed_hamiltonian


# assuming ToricCode and perturbed_hamiltonian are in scope, e.g.
# from your_module import ToricCode, perturbed_hamiltonian

Lx, Ly = 2, 2
q = 4
hs = np.round(np.linspace(0.0, 1.0, 26), 2)  # 0.00, 0.04, ..., 1.00 (same grid as your collaborator)

tc = ToricCode(Lx, Ly)

energies = []
for h in hs:
    Hh = perturbed_hamiltonian(Lx, Ly, h=h, direction='Z')  # same as their data unless they used XZ
    E0, psi0 = tc.groundstate(hamiltonian=Hh)
    energies.append(float(E0)/q)

d = pd.DataFrame({"hs": hs, "es": energies})

print(f'Grid: {Lx}x{Ly}')
print(d)
# Convenience arrays for plotting:
hs_arr = d["hs"].values
exactes = d["es"].values

# ---- Plot ----
plt.figure()
plt.plot(hs_arr, exactes, marker='o')
plt.xlabel('h')
plt.ylabel('E/n')
plt.title(f'Exact Energy ({Lx}x{Ly} grid, {q} qubits)')

# ---- Save ----
os.makedirs("plots", exist_ok=True)
outfile = f"plots/exact_energy_{Lx}x{Ly}.png"
plt.savefig(outfile, dpi=300, bbox_inches='tight')

plt.close()  # important when running scripts (prevents memory buildup)

print(f"Saved plot to {outfile}")