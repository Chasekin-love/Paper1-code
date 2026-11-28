import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

lam_range = np.linspace(0.01, 0.50, 60)
theta_values = np.linspace(0.0, 1.0, 11)
r_cases = [1.0, 2.0, 3.0]
titles = [r'(a) $r = 1$',
          r'(b) $r = 2$',
          r'(c) $r = 3$']

print(">>> Computing the no-AIGC baseline ...")
rho_I_noAIGC = m.mmca_steady(lam_range, 0.0, 1.0, aigc=False)[0]

rho_I = np.zeros((len(r_cases), len(theta_values), len(lam_range)))
for idx, r in enumerate(r_cases):
    print(f">>> Computing panel {titles[idx]} ...")
    rho_I[idx] = m.mmca_steady(lam_range[None, :], theta_values[:, None], r)[0]

np.savez(os.path.join(DATA_DIR, 'fig5.npz'), lam_range=lam_range, theta_values=theta_values,
         r_cases=r_cases, rho_I=rho_I, rho_I_noAIGC=rho_I_noAIGC)

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 17,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 14
})

fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), dpi=300)
plt.subplots_adjust(wspace=0.28, left=0.06, right=0.92, top=0.95, bottom=0.10)

colors = ['#2166ac', '#4393c3', '#67a9cf', '#92c5de', '#d1e5f0',
          '#c7e9c0', '#a1d99b', '#74c476', '#238b45']
cmap = LinearSegmentedColormap.from_list('custom', colors, N=256)
norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
baseline_color = '#d62728'

for idx, r in enumerate(r_cases):
    ax = axes[idx]

    ax.plot(lam_range, rho_I_noAIGC, color=baseline_color, linestyle='--', linewidth=2.5, zorder=10, label='Without AIGC')

    for j, theta in enumerate(theta_values):
        ax.plot(lam_range, rho_I[idx, j], color=cmap(norm(theta)), linestyle='-', linewidth=2.0, alpha=0.85, zorder=5)

    ax.set_xlim(0.0, 0.50)
    ax.set_xticks(np.arange(0.0, 0.51, 0.1))
    ax.set_ylim(-0.005, 0.4)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel(r'$\lambda$')
    ax.set_ylabel(r'$\rho^I(\infty)$')

    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_linewidth(1.5)
    ax.tick_params(axis='both', which='major', length=0, width=0, direction='in', top=True, right=True, labelcolor='#333333')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_title(titles[idx], loc='left', fontsize=16, fontweight='bold', pad=8)

    if idx == 0:
        ax.legend(loc='upper left', framealpha=0.9, edgecolor='gray')

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), aspect=30, pad=0.02)
cbar.ax.text(0.5, 1.03, r'$\theta$', transform=cbar.ax.transAxes,
             fontsize=20, ha='center', va='bottom', fontweight='bold')
cbar.ax.tick_params(labelsize=15)
cbar.outline.set_linewidth(1.5)

ns.save(fig, 'fig5', FIG_DIR)
print(">>> Saved figures/fig5.png / fig5.pdf")
