# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Find ground state for a given Hamiltonian using the dynamic parameterized quantum circuit ansatz."""
import sys
from functools import partial

from scipy.optimize import minimize
from dataclasses import dataclass

import tensornetwork as tn

# import tensorcircuit under the numpy backend (safe during import)
tn.set_default_backend("numpy")
import tensorcircuit as tc

# then set tensorcircuits backend to jax
K = tc.set_backend("jax")

import tensorcircuit.quantum as qu
from tensorcircuit.templates.measurements import operator_expectation, sparse_expectation
from jax import config
from tqdm import tqdm
config.update("jax_enable_x64", True)
from jax import numpy as jnp
import cotengra as ctg
optr = ctg.ReusableHyperOptimizer(
    methods=["greedy"],
    parallel=False,
    minimize="combo",
    # max_time=120,
    max_repeats=200,
    progbar=True,
    directory=True,
)
import warnings
warnings.filterwarnings("ignore", message=".*The inputs or output of this tree are not ordered.*")

def opt_reconf(inputs, output, size, **kws):
    tree = optr.search(inputs, output, size)
    tree_r = tree.subtree_reconfigure_forest(
        progbar=True, num_trees=4, num_restarts=20, subtree_weight_what=("size",),
        parallel=False
    )
    return tree_r.get_path()
K = tc.set_backend("jax")
tc.set_contractor("custom", optimizer=optr, preprocessing=True)

import optax

from src.probabilistic_resets.generate_ansatz import *


def energy(ansatz,params):
    energy_temp = ansatz.energy_from_params(params)
    # TODO: lightcone, bond dim
    return energy_temp

def energy_from_params(self,params):
    if self.use_prob_resets:
        qc = construct_dyn_circuit_toriccodelattice_prob_resets(params,self.Lx,self.Ly,self.nlayers,self.howoften_toreset)
    else:
        qc = construct_dyn_circuit_toriccodelattice(params,self.Lx,self.Ly,self.nlayers,self.howoften_toreset)
    return sparse_expectation(qc,self.fullham)


cost_grad = K.jit(K.value_and_grad(energy,argnums=[1]), static_argnums=[0])
grad = jax.jit(lambda *a, **k: cost_grad(*a, **k)[1]) #TODO Evaluate the bond dimension of the underlying MPO
costs_vmapped = K.jit(K.vmap(energy,vectorized_argnums=[1]),static_argnums=[0])
grad_vmapped = K.jit(K.vmap(grad,vectorized_argnums=[1]),static_argnums=[0])
cost_vvag = K.jit(K.vmap(cost_grad,
                        vectorized_argnums=[1]
                        ),
                    static_argnums=[0]
                    )

def purity_from_params(self,params):
    t = ToricCode(self.Lx,self.Ly)
    n = t.num_qubits
    if self.use_prob_resets:
        qc = construct_dyn_circuit_toriccodelattice_prob_resets(params,self.Lx,self.Ly,self.nlayers,self.howoften_toreset)
    else:
        qc = construct_dyn_circuit_toriccodelattice(params,self.Lx,self.Ly,self.nlayers,self.howoften_toreset)
    s = qc.state()
    if qc._nqubits - n > n:
        cut = range(n)
    else:
        cut = range(n,qc._nqubits)

    rho = qu.reduced_density_matrix(s, cut=list(cut))
    return K.exp(-qu.renyi_entropy(rho,2))

purity = K.jit(purity_from_params,static_argnums=[0])
purity_vec = K.jit(K.vmap(purity,vectorized_argnums=[1]),static_argnums=[0])

@dataclass
class ToricCodeAnsatz:
    """
    A class that manages all relevant settings, including optimization options.
    """
    Lx: int = 2
    Ly: int = 2
    nlayers: int = 2
    howoften_toreset: int = 1
    h : float = 0.0
    trials: int = 10
    maxiter: int = 2001
    howoften_tosave: int = 10
    learning_rate : float = 1e-2
    sparse : bool = True
    use_prob_resets: bool = False  # If True, use probabilistic resets on system qubits

    def __post_init__(self):
        self.tc = ToricCode(self.Lx,self.Ly)
        self.nplaquettes = (self.Lx-1)*(self.Ly-1)
        
        if self.use_prob_resets:
            # Probabilistic resets on system qubits (direction=1 by default)
            # Resets are applied every layer
            self.nresets_per_layer = get_nresets_per_layer_toriccode(self.Lx, self.Ly, reset_direction=1)
            self.total_resets = self.nresets_per_layer * self.nlayers
            
            # Each reset needs 2 ancillas: one for probability control, one for purification
            self.nancillas = 2 * self.total_resets
            
            # Parameters: unitaries + reset probabilities + final single qubit unitaries
            # - Unitaries: nplaquettes * 4 * 9 * nlayers
            # - Reset probabilities: total_resets (= nresets_per_layer * nlayers)
            # - Final single qubit unitaries: 3 * num_qubits
            self.nparams = self.nplaquettes * 4 * 9 * self.nlayers + self.total_resets + 3 * self.tc.num_qubits
        else:
            # Original method: ancilla measurements
            self.nmeasurements = self.nplaquettes * (self.nlayers // self.howoften_toreset)
            self.nancillas = self.nplaquettes + self.nmeasurements
            self.nparams = self.nplaquettes * 4 * 9 * self.nlayers + 3 * self.tc.num_qubits
        
        print(self.__dict__)
        if self.sparse:
            print("Building full Hamiltonian")
            sys.stdout.flush()
            self.fullham = self.get_full_hamiltonian()
            print("Done")
        self.initparams = self.initialise_parameters()

    def __hash__(self):
        return hash((self.Lx, self.Ly, self.nlayers, self.howoften_toreset, self.h, self.trials, self.maxiter, self.howoften_tosave, self.learning_rate, self.sparse))

    def __eq__(self, other):
        return self.__dict__ == other.__dict__

    def get_full_hamiltonian(self):
        strings, weights = self.tc.hamiltonian_tc(1-self.h,self.nancillas)
        perturbed_strings, perturbed_weights = self.tc.hamiltonian_tc_perturbation(self.h,self.nancillas)

        strings.extend(perturbed_strings)
        weights = np.concatenate((weights,perturbed_weights))
        self.fullham = qu.PauliStringSum2COO(strings, weights)
        return self.fullham

    def initialise_parameters(self):
        randint = np.random.randint(1e5)
        key = jax.random.PRNGKey(randint)
        param = jax.random.uniform(key,
        shape=[self.trials,self.nparams],
        minval=0,maxval=jnp.pi)
        return param

    def energy_from_params(self,params):
        qc = construct_dyn_circuit_toriccodelattice(params,self.Lx,self.Ly,self.nlayers,self.howoften_toreset)
        bond_dim = qc.split.get("max_singular_values")
        print('bond dim = ', bond_dim)
        if self.sparse:
            return sparse_expectation(qc,self.fullham)
        else:
            energy = 0.0
            t = self.tc
            stars = t.all_stars()
            plqs = t.all_plaquettes()
            for s in stars:
                terms = tuple((tc.gates.z(), [term]) for term in s)
                energy -= (1-self.h) * qc.expectation(*terms)
            for p in plqs:
                terms = tuple((tc.gates.x(), [term]) for term in p)
                energy -= (1-self.h) * qc.expectation(*terms)

            allzs = []
            for _ in range(t.num_qubits):
                energy -= self.h*qc.expectation((tc.gates.z(), [_]))
            return K.real(energy) #TODO: How to get the bond dim and lightcone of the MPO??

    def optimize(self):
        params = jnp.array(self.initparams)
        self.allpurities = np.zeros((self.trials,1+ self.maxiter//self.howoften_tosave))
        self.allenergies = np.zeros((self.trials,1+ self.maxiter//self.howoften_tosave))
        counter = 0
        optimizer = optax.adam(learning_rate=self.learning_rate)
        opt_state = optimizer.init(params)

        with tqdm(range(self.maxiter), miniters=self.howoften_tosave,mininterval=1) as pbar:
            for i in pbar:
                value, gradient = cost_vvag(self,params)
                updates, opt_state = optimizer.update(gradient[0], opt_state)
                params = optax.apply_updates(params, updates)
                if i % self.howoften_tosave == 0:
                    self.allenergies[:,counter] = value
                    self.allpurities[:,counter] = purity_vec(self,params)
                    counter += 1
                    pbar.set_postfix_str(f"Current value: {str(jnp.min(value))}")

        return value, params, self.allenergies, self.allpurities

    def get_initial_costs(self):
        params = jnp.array(self.initparams)
        values = costs_vmapped(self,params)
        return values
#TODO
    """
    def get_bond_dim_grad(self):
        params = jnp.array(self.initparams)
        grad_ops = grad_vmapped(self, params)
        bond_dim = qc.split.get("max_singular_values")
        print('bond dim = ', bond_dim)
        return bond_dim

    def mpo_bond_dims(qop: tc.quantum.QuOperator):
        # Internal edges are those that connect two nodes and are not dangling (not in/out physical legs).
        dims = []
        for node in qop.nodes:
            for e in node.edges:
                if not e.is_dangling() and e.node1 is not None and e.node2 is not None:
                    # Avoid double counting by imposing an ordering
                    if id(e.node1) < id(e.node2):
                        dims.append(e.dimension)
        return dims

    def mpo_max_bond_dim(qop: tc.quantum.QuOperator):
        dims = mpo_bond_dims(qop)
        return max(dims) if dims else 1  # product operator has no internal bonds
        """


