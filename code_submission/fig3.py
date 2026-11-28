import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
SEED = 2024
rng = np.random.default_rng(SEED)

lam = 0.35
r = 1.0

print(f"Generating ER network with N={m.N} ...")
B = m.er_network(seed=SEED)

print(f"Computing MMCA and MC cognitive densities at λ={lam}, r={r:g} ...")
theta_theory = np.linspace(0.0, 1.0, 50)
theta_mc = np.linspace(0.0, 1.0, 15)

_, rho_th = m.mmca_steady(lam, theta_theory, r)
rho_mc = np.array([m.mc_steady(B, lam, theta, r, rng)[1] for theta in tqdm(theta_mc, desc="MC Progress")])

np.savez(os.path.join(DATA_DIR, 'fig3.npz'), lam=lam, r=r, theta_theory=theta_theory, rho_th=rho_th,
         theta_mc=theta_mc, rho_mc=rho_mc)

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.dpi': 300
})

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
plt.subplots_adjust(wspace=0.30, left=0.08, right=0.98, top=0.90, bottom=0.18)

c_G = '#e41a1c'

panels = [(m.G, r'$\rho^G(\infty)$', '(a) UGC Density'),
          (m.A, r'$\rho^A(\infty)$', '(b) AIGC Density'),
          (m.P, r'$\rho^P(\infty)$', '(c) PGC Density')]

for i, (ax, (X, ylabel, _)) in enumerate(zip(axes, panels)):
    ax.plot(theta_theory, rho_th[:, X], color=c_G, linestyle='', marker='o',
            markerfacecolor='none', markersize=10, markeredgewidth=1.4, label='Theory (MMCA)')
    ax.plot(theta_mc, rho_mc[:, X], color=c_G, linestyle='', marker='s', markersize=6,
            markeredgecolor='black', markerfacecolor='none', markeredgewidth=1.0, alpha=0.9, label='Simulation (MC)')
    ax.set_ylabel(ylabel, fontsize=16)

    ax.set_xlabel(r'$\theta$', fontsize=16)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.05, 0.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(axis='both', which='major', length=0, width=1.0, direction='in', top=True, right=True, labelsize=16)

    if i == 0:
        ax.legend(loc='lower right', fontsize=14, frameon=False)

for ax, (_, _, title) in zip(axes, panels):
    pos = ax.get_position()
    fig.text(pos.x0, pos.y1 + 0.015, title, fontsize=16, ha='left', va='bottom')

ns.save(fig, 'fig3', FIG_DIR)
print("Saved figures/fig3.png / fig3.pdf")
