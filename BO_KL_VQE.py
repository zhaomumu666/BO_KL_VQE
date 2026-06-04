"""
====================================================================
BO-VQE-KL FRAMEWORK  —  v2  (full fixes)
====================================================================
What changed from v1 and WHY:

FIX-A  Local refinement after BO
  BO is a GLOBAL search; it finds a good basin but cannot converge
  inside it because the candidate pool is too sparse in high-D.
  After BO we run scipy L-BFGS-B (derivative-free finite diff) from
  the best found point.  This closes the remaining gap.

FIX-B  Candidate resampling around best point
  Every RESAMPLE_EVERY iters, 500 candidates are added around the
  current best (Gaussian noise, std=0.3 rad).  This gives EI
  something useful to pick from during exploitation.

FIX-C  HEA_LAYERS = 1  (8 params instead of 16)
  For a 4-qubit H2 problem, 1 layer is expressive enough and
  halves the search dimension, making BO much more effective.

FIX-D  Expressibility = KL(BO-weighted fidelity || Haar) per iter
  At each iteration we sample parameter pairs proportionally to
  p_min (BO's belief about good parameters) and compute the
  fidelity distribution KL from Haar.  This shows how the
  optimiser's focus changes effective expressibility over time.
  This is the quantity from Sim et al. (2019) expressibility paper.
  Lower KL = closer to Haar = more expressive.

FIX-E  UCCSD parameter range = [-0.5, 0.5]
  UCCSD parameters are coupled-cluster amplitudes which start near
  zero.  Initialising in [0, 2pi] makes BO search the wrong region.

FIX-F  GP n_restarts_optimizer = 5
  More restarts helps find the true marginal likelihood optimum in
  multi-modal kernel hyperparameter landscapes.
====================================================================
"""
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import qmc
from scipy.stats import norm as sp_norm
from scipy.integrate import quad
from scipy.optimize import minimize as sp_minimize

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Kernel, Hyperparameter, WhiteKernel

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD

# ====================================================================
# GLOBAL CONFIG
# ====================================================================
np.random.seed(42)
N_QUBITS        = 4
HEA_LAYERS      = 1        # FIX-C: 1 layer = 8 params
INITIAL_POINTS  = 15
N_BO_ITERS      = 100
N_CANDIDATES    = 8000
RESAMPLE_EVERY  = 20       # FIX-B
RESAMPLE_N      = 500
RESAMPLE_STD    = 0.3
EPS             = 1e-12
PARAM_MIN       = 0.0
PARAM_MAX       = 2 * np.pi

# ====================================================================
# H2 HAMILTONIAN
# ====================================================================
print("="*70)
print("BUILDING H2 HAMILTONIAN  (STO-3G, JW mapping)")
print("="*70)

driver  = PySCFDriver(atom="H 0 0 0; H 0 0 0.745", basis="sto3g",
                      charge=0, spin=0)
problem = driver.run()
mapper  = JordanWignerMapper()
qubit_hamiltonian  = mapper.map(problem.hamiltonian.second_q_op())
NUCLEAR_REPULSION  = problem.nuclear_repulsion_energy
ham_mat            = qubit_hamiltonian.to_matrix()
EXACT_TOTAL_ENERGY = float(np.real(np.linalg.eigvalsh(ham_mat)[0])) \
                     + NUCLEAR_REPULSION
print(f"Exact ground-state energy : {EXACT_TOTAL_ENERGY:.6f} Ha\n")

# ====================================================================
# VQE KERNEL  (with analytic gradients so sklearn can tune sigma_0, gamma)
# k(x,x') = sigma_0^2 * prod_d [ (gamma^2 + 2*cos(xd-xd'))/(gamma^2+2) ]
# ====================================================================
class VQEKernel(Kernel):
    def __init__(self, sigma_0=1.0, gamma=1.0):
        self.sigma_0 = sigma_0
        self.gamma   = gamma

    @property
    def is_stationary(self): return True

    @property
    def hyperparameters(self):
        return [Hyperparameter("sigma_0", "numeric", (1e-2, 1e2)),
                Hyperparameter("gamma",   "numeric", (1e-2, 1e2))]

    @property
    def theta(self):
        return np.log([self.sigma_0, self.gamma])

    @theta.setter
    def theta(self, v):
        self.sigma_0 = np.exp(v[0])
        self.gamma   = np.exp(v[1])

    @property
    def bounds(self):
        return np.log([[1e-2, 1e2], [1e-2, 1e2]])

    def __call__(self, X, Y=None, eval_gradient=False):
        Y    = X if Y is None else Y
        diff = X[:, np.newaxis, :] - Y[np.newaxis, :, :]  # (n,m,d)
        g2     = self.gamma ** 2
        denom  = g2 + 2.0
        cos_d  = np.cos(diff)                              # (n,m,d)
        factor = (g2 + 2.0 * cos_d) / denom               # (n,m,d)
        K = (self.sigma_0 ** 2) * np.prod(factor, axis=-1)

        if not eval_gradient:
            return K

        # d/d(log sigma_0): K = sigma_0^2 * rest  =>  dK/d(log s0) = 2K
        dK_ds0 = 2.0 * K

        # d/d(log gamma)
        d_fac_dg2  = (2.0 * cos_d - 2.0) / (denom ** 2)
        prod_all   = np.prod(factor, axis=-1, keepdims=True)
        ratio      = np.where(np.abs(factor) > EPS,
                               prod_all / factor,
                               np.zeros_like(factor))
        dK_dg2    = (self.sigma_0 ** 2) * np.sum(d_fac_dg2 * ratio, axis=-1)
        dK_dgamma = 2.0 * (self.gamma ** 2) * dK_dg2

        grad = np.stack([dK_ds0, dK_dgamma], axis=-1)
        return K, grad

    def diag(self, X):
        return np.full(X.shape[0], self.sigma_0 ** 2)

    def __repr__(self):
        return f"VQEKernel(s0={self.sigma_0:.3f}, g={self.gamma:.3f})"


# ====================================================================
# ACQUISITION: Expected Improvement (minimisation version)
# ====================================================================
def acquisition_ei(gp, X_cand, y_best, xi=0.005):
    """
    EI for minimisation:  EI(x) = (y_best - xi - mu)*Phi(z) + sigma*phi(z)
    Also returns p_min (posterior probability each candidate is global min)
    used for BO-weighted expressibility KL — NOT for point selection.
    """
    mu, sigma = gp.predict(X_cand, return_std=True)
    sigma = np.clip(sigma, 1e-9, None)

    improvement = (y_best - xi) - mu
    z  = improvement / sigma
    ei = improvement * sp_norm.cdf(z) + sigma * sp_norm.pdf(z)
    ei = np.clip(ei, 0.0, None)

    # p_min via posterior sampling (for KL expressibility only)
    s = np.random.normal(mu, sigma, (1000, len(mu)))
    p_min = np.bincount(np.argmin(s, axis=1),
                        minlength=len(mu)).astype(float)
    p_min = np.clip(p_min / p_min.sum(), EPS, 1.0)
    return ei, p_min


# ====================================================================
# ENERGY EVALUATOR
# ====================================================================
def evaluate_energy(ansatz, params):
    psi = Statevector(ansatz.assign_parameters(params))
    return float(np.real(psi.expectation_value(qubit_hamiltonian))) \
           + NUCLEAR_REPULSION


# ====================================================================
# ANSATZ BUILDERS
# ====================================================================
def build_hea_ansatz(n_qubits, n_layers):
    params = ParameterVector("th", 2 * n_qubits * n_layers)
    qc = QuantumCircuit(n_qubits)
    p = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            qc.ry(params[p], q); p += 1
            qc.rz(params[p], q); p += 1
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
    return qc


def build_uccsd_ansatz():
    hf = HartreeFock(problem.num_spatial_orbitals,
                     problem.num_particles, mapper)
    return UCCSD(problem.num_spatial_orbitals,
                 problem.num_particles, mapper, initial_state=hf)


# ====================================================================
# HAAR EXPRESSIBILITY
# FIX-D: N = 2**n_qubits  (was 2*n_qubits — wrong Hilbert-space dim)
# ====================================================================
def haar_fidelity_pdf(F, N):
    return (N - 1) * (1 - F) ** (N - 2)


def haar_bin_probs(n_qubits, n_bins=75):
    N     = 2 ** n_qubits          # correct Hilbert-space dimension
    edges = np.linspace(0, 1, n_bins + 1)
    probs = [quad(haar_fidelity_pdf, edges[i], edges[i+1],
                  args=(N,))[0] for i in range(n_bins)]
    probs = np.array(probs)
    return probs / probs.sum()


HAAR_PROBS = haar_bin_probs(N_QUBITS)   # pre-compute once


def kl_from_haar(ansatz, p_min=None, X_cand=None,
                 n_samples=2000, n_bins=75):
    """
    KL( empirical_fidelity_distribution || Haar )

    If p_min + X_cand are given:
        sample parameter pairs weighted by p_min  →  BO-weighted expressibility
        This tells you how expressive the REGION the optimiser currently focuses
        on is, relative to Haar-random.
    Else:
        sample uniformly  →  baseline (architecture-level) expressibility.

    Interpretation
    --------------
    Lower KL  = fidelity distribution closer to Haar = MORE expressive.
    An ansatz that can reach any state uniformly has KL ~ 0.
    An ansatz stuck near one state will have a fidelity distribution
    concentrated near 1, giving high KL from the flat Haar distribution.
    """
    n_params   = ansatz.num_parameters
    fidelities = []
    for _ in range(n_samples):
        if p_min is not None and X_cand is not None:
            i1  = np.random.choice(len(X_cand), p=p_min)
            i2  = np.random.choice(len(X_cand), p=p_min)
            ns  = np.random.normal(0, 0.1, n_params)
            v1  = np.clip(X_cand[i1] + ns, PARAM_MIN, PARAM_MAX)
            ns  = np.random.normal(0, 0.1, n_params)
            v2  = np.clip(X_cand[i2] + ns, PARAM_MIN, PARAM_MAX)
        else:
            v1 = np.random.uniform(PARAM_MIN, PARAM_MAX, n_params)
            v2 = np.random.uniform(PARAM_MIN, PARAM_MAX, n_params)
        psi1 = Statevector(ansatz.assign_parameters(v1))
        psi2 = Statevector(ansatz.assign_parameters(v2))
        fidelities.append(state_fidelity(psi1, psi2))

    hist, _ = np.histogram(fidelities, bins=n_bins, range=(0, 1))
    emp  = hist.astype(float)
    emp /= emp.sum()
    emp_c  = np.clip(emp,        EPS, 1.0)
    haar_c = np.clip(HAAR_PROBS, EPS, 1.0)
    return float(np.sum(emp_c * np.log(emp_c / haar_c)))


# ====================================================================
# MAIN BO-VQE LOOP
# ====================================================================
def run_bo_vqe(ansatz, name, param_range=None):
    """
    Returns
    -------
    energy_hist   : list – best observed energy at each BO iteration
    kl_hist       : list – KL(BO-weighted fidelity || Haar) per iteration
    kl_baseline   : float – KL with uniform sampling (architecture baseline)
    X_cand_final  : final candidate pool (np.ndarray)
    p_min_final   : final p_min distribution (np.ndarray)
    """
    if param_range is None:
        param_range = (PARAM_MIN, PARAM_MAX)
    lo, hi = param_range
    n_params = ansatz.num_parameters

    print(f"\n{'='*70}")
    print(f"BO-VQE : {name}   n_params={n_params}   "
          f"param_range=[{lo:.2f}, {hi:.2f}]")
    print(f"{'='*70}")

    # Initial LHS candidate pool
    lhs    = qmc.LatinHypercube(d=n_params, seed=42)
    X_cand = qmc.scale(lhs.random(N_CANDIDATES), lo, hi)

    # Initial random training data
    X_train = np.random.uniform(lo, hi, (INITIAL_POINTS, n_params))
    y_train = np.array([evaluate_energy(ansatz, x) for x in X_train])
    print(f"  Random init best : {np.min(y_train):.6f} Ha")

    # GP
    kernel = VQEKernel(sigma_0=1.0, gamma=1.0) \
           + WhiteKernel(noise_level=1e-4,
                         noise_level_bounds=(1e-6, 1e-1))
    gp = GaussianProcessRegressor(
        kernel=kernel, alpha=1e-6,
        normalize_y=True, n_restarts_optimizer=5)   # FIX-F
    gp.fit(X_train, y_train)

    energy_hist = []
    kl_hist     = []
    p_min_final = None

    for it in range(N_BO_ITERS):
        y_best = float(np.min(y_train))

        # FIX-B: add local candidates around current best
        if it > 0 and it % RESAMPLE_EVERY == 0:
            best_x = X_train[np.argmin(y_train)]
            local  = best_x + np.random.normal(0, RESAMPLE_STD,
                                               (RESAMPLE_N, n_params))
            local  = np.clip(local, lo, hi)
            X_cand = np.vstack([X_cand, local])

        # Acquisition & selection (EI, not sigma)
        ei, p_min = acquisition_ei(gp, X_cand, y_best)
        p_min_final = p_min.copy()
        next_x  = X_cand[np.argmax(ei)]
        next_y  = evaluate_energy(ansatz, next_x)

        X_train = np.vstack([X_train, next_x])
        y_train = np.hstack([y_train, next_y])
        gp.fit(X_train, y_train)

        best_e = float(np.min(y_train))
        energy_hist.append(best_e)

        # FIX-D: BO-weighted expressibility KL (cheap: 400 samples)
        kl_val = kl_from_haar(ansatz, p_min=p_min, X_cand=X_cand,
                               n_samples=400)
        kl_hist.append(kl_val)

        if (it + 1) % 10 == 0 or it == 0:
            gap = best_e - EXACT_TOTAL_ENERGY
            print(f"  Iter {it+1:3d}/{N_BO_ITERS} | "
                  f"Best E = {best_e:.6f} Ha | Gap = {gap:+.6f} Ha | "
                  f"KL_expr = {kl_val:.4f}")

    # ------------------------------------------------------------------
    # FIX-A: Local refinement  — closes the gap BO leaves behind
    # ------------------------------------------------------------------
    print("\n  [Local refinement via L-BFGS-B] ...")
    x0     = X_train[np.argmin(y_train)]
    result = sp_minimize(
        lambda x: evaluate_energy(ansatz, x),
        x0, method="L-BFGS-B",
        bounds=[(lo, hi)] * n_params,
        options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7})

    refined_e = float(result.fun)
    if refined_e < np.min(y_train):
        energy_hist.append(refined_e)
        kl_hist.append(kl_hist[-1])  # architecture unchanged

    final_best = min(energy_hist)
    gap_final  = final_best - EXACT_TOTAL_ENERGY
    ca = "YES" if abs(gap_final) < 1.6e-3 else "NO"
    print(f"  After refinement : {final_best:.6f} Ha  "
          f"| gap = {gap_final*1000:+.3f} mHa | ChemAcc: {ca}")

    # Baseline expressibility (uniform, architecture-level)
    print("  Computing baseline expressibility (uniform sampling) ...")
    kl_base = kl_from_haar(ansatz, p_min=None, n_samples=1500)
    print(f"  Baseline KL(uniform || Haar) = {kl_base:.4f}")

    return energy_hist, kl_hist, kl_base, X_cand, p_min_final


# ====================================================================
# PLOTTING
# ====================================================================
def plot_results(hea_energy,   hea_kl,   hea_kl_base,
                 uccsd_energy, uccsd_kl, uccsd_kl_base):
    save_dir = os.path.expanduser("~/results")
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    # Panel 1 – Energy convergence
    ax = axes[0]
    ax.plot(hea_energy,   label="HEA",   color="steelblue",  lw=1.8)
    ax.plot(uccsd_energy, label="UCCSD", color="darkorange", lw=1.8)
    ax.axhline(EXACT_TOTAL_ENERGY, color="red", ls="--", lw=1.5,
               label=f"Exact ({EXACT_TOTAL_ENERGY:.4f} Ha)")
    ax.set_xlabel("BO Iteration"); ax.set_ylabel("Total Energy (Hartree)")
    ax.set_title("Energy Convergence", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Panel 2 – Expressibility KL over iterations  [FIX-D]
    ax = axes[1]
    ax.plot(range(1, len(hea_kl)+1),   hea_kl,   color="steelblue",
            lw=1.8, label="HEA (BO-weighted)")
    ax.plot(range(1, len(uccsd_kl)+1), uccsd_kl, color="darkorange",
            lw=1.8, label="UCCSD (BO-weighted)")
    ax.axhline(hea_kl_base,   color="steelblue",  ls=":", lw=1.3,
               label=f"HEA uniform ({hea_kl_base:.3f})")
    ax.axhline(uccsd_kl_base, color="darkorange",  ls=":", lw=1.3,
               label=f"UCCSD uniform ({uccsd_kl_base:.3f})")
    ax.set_xlabel("BO Iteration")
    ax.set_ylabel("KL( fidelity || Haar )   [lower = more expressive]")
    ax.set_title("Expressibility During Optimisation\n"
                 "(BO-weighted parameter sampling)", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 3 – Summary bar chart
    ax = axes[2]
    labels = ["HEA\nuniform", "HEA\nBO-wt",
              "UCCSD\nuniform", "UCCSD\nBO-wt"]
    values = [hea_kl_base,   hea_kl[-1],
              uccsd_kl_base, uccsd_kl[-1]]
    colors = ["#5B9BD5", "#2E75B6", "#ED7D31", "#C55A11"]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("KL divergence from Haar\n[lower = more expressive]")
    ax.set_title("Expressibility Summary\nUniform vs BO-Weighted Sampling",
                 fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(save_dir, "bo_vqe_kl_v2.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved -> {path}")


# ====================================================================
# MAIN
# ====================================================================
if __name__ == "__main__":
    hea_ansatz   = build_hea_ansatz(N_QUBITS, HEA_LAYERS)
    uccsd_ansatz = build_uccsd_ansatz()

    print(f"HEA   : {hea_ansatz.num_parameters} parameters  "
          f"(param space [0, 2pi]^{hea_ansatz.num_parameters})")
    print(f"UCCSD : {uccsd_ansatz.num_parameters} parameters  "
          f"(param space [-0.5, 0.5]^{uccsd_ansatz.num_parameters})")

    # HEA: rotation angles in [0, 2pi]
    hea_energy, hea_kl, hea_kl_base, hea_X, hea_pmin = \
        run_bo_vqe(hea_ansatz, "HEA",
                   param_range=(PARAM_MIN, PARAM_MAX))

    # UCCSD: coupled-cluster amplitudes near zero  [FIX-E]
    uccsd_energy, uccsd_kl, uccsd_kl_base, uccsd_X, uccsd_pmin = \
        run_bo_vqe(uccsd_ansatz, "UCCSD",
                   param_range=(-0.5, 0.5))

    # ---- Final summary ----
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"  Gap = Best_E - Exact_E  (chemical accuracy threshold = 1.6 mHa)")
    print(f"  KL_uniform  = KL(fidelity || Haar) with uniform param sampling")
    print(f"  KL_BO_wt    = KL(fidelity || Haar) with BO-weighted sampling")
    print()
    hdr = (f"{'Ansatz':<8}  {'Best E':>10}  {'Exact E':>10}  "
           f"{'Gap mHa':>9}  {'KL_unif':>9}  {'KL_BO':>9}  ChemAcc")
    print(hdr); print("-" * len(hdr))
    for nm, eh, kl_h, kl_b in [("HEA",   hea_energy,   hea_kl,   hea_kl_base),
                                ("UCCSD", uccsd_energy, uccsd_kl, uccsd_kl_base)]:
        best = min(eh)
        gap  = (best - EXACT_TOTAL_ENERGY) * 1000
        ca   = "YES" if abs(gap) < 1.6 else "NO"
        print(f"{nm:<8}  {best:>10.6f}  {EXACT_TOTAL_ENERGY:>10.6f}  "
              f"{gap:>9.3f}  {kl_b:>9.4f}  {kl_h[-1]:>9.4f}  {ca}")

    plot_results(hea_energy,   hea_kl,   hea_kl_base,
                 uccsd_energy, uccsd_kl, uccsd_kl_base)