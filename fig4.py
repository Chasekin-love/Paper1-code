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

r = 1.0
print(f"Generating ER network with N={m.N} ...")
B = m.er_network(seed=SEED)

lam_line = np.linspace(0.05, 0.50, 50)
lam_mc = np.linspace(0.05, 0.50, 15)

scenarios = [
    {'title': r'(a) $\theta=0.2$', 'theta': 0.2},
    {'title': r'(b) $\theta=0.4$', 'theta': 0.4},
    {'title': r'(c) $\theta=0.6$', 'theta': 0.6}
]

rho_I_th, rho_I_mc = [], []
for s in scenarios:
    print(f"\nComputing panel {s['title']} ...")
    rho_I_th.append(m.mmca_steady(lam_line, s['theta'], r)[0])
    rho_I_mc.append([m.mc_steady(B, lam, s['theta'], r, rng)[0] for lam in tqdm(lam_mc, desc="MC Progress")])
rho_I_th, rho_I_mc = np.array(rho_I_th), np.array(rho_I_mc)

np.savez(os.path.join(DATA_DIR, 'fig4.npz'), r=r, theta=[s['theta'] for s in scenarios],
         lam_line=lam_line, rho_I_th=rho_I_th, lam_mc=lam_mc, rho_I_mc=rho_I_mc)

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

c_G = '#d62728'

for idx, s in enumerate(scenarios):
    ax = axes[idx]

    ax.plot(lam_line, rho_I_th[idx], color=c_G, linestyle='', marker='o',
            markerfacecolor='none', markersize=10, markeredgewidth=1.4, label='Theory (MMCA)')

    ax.plot(lam_mc, rho_I_mc[idx], linestyle='', marker='s', markeredgecolor='black',
            markerfacecolor='none', markersize=6, markeredgewidth=1.0, alpha=0.8, label='Simulation (MC)')

    ax.set_xlabel(r'$\lambda$', fontsize=16)
    ax.set_ylabel(r'$\rho^I(\infty)$', fontsize=16)

    ax.set_xlim(0.05, 0.50)
    ax.set_ylim(-0.05, 0.50)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(axis='both', which='major', length=0, width=1.0, direction='in',
                   top=True, right=True, labelsize=16)
    ax.grid(False)

    if idx == 0:
        ax.legend(loc='lower right', fontsize=14, frameon=False)

for ax, s in zip(axes, scenarios):
    pos = ax.get_position()
    fig.text(pos.x0, pos.y1 + 0.015, s['title'], fontsize=16, ha='left', va='bottom')

ns.save(fig, 'fig4', FIG_DIR)
print("Saved figures/fig4.png / fig4.pdf")
