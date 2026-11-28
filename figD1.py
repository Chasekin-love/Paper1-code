import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import nature_style as ns
import model as m
import model_ba as mb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

theta = 0.4
r = 1.0
lam_line = np.linspace(0.01, 0.70, 70)
lam_mc = np.linspace(0.05, 0.70, 14)
rng = np.random.default_rng(mb.SEED)

print("\n>>> [1/3] Individual-level MMCA on BA: ρ^I(∞) vs λ ...")
rho_I_ba = np.array([mb.mmca_ba(lam, theta, r)[0][0] for lam in tqdm(lam_line)])

print(f"\n>>> [2/3] MC on BA: ρ^I(∞) vs λ ({m.MC_RUNS} runs per point) ...")
rho_I_mc = np.zeros(len(lam_mc))
rho_I_mc_std = np.zeros(len(lam_mc))
for i, lam in enumerate(tqdm(lam_mc)):
    res = m.mc_steady(mb.B, lam, theta, r, rng)
    rho_I_mc[i], rho_I_mc_std[i] = res[0], res[2]

print("\n>>> [3/3] Mean-field MMCA on ER (reference): ρ^I(∞) vs λ ...")
rho_I_er = m.mmca_steady(lam_line, theta, r)[0]

lam_c_ba = float(mb.lam_c_ba(theta, r))
lam_c_er = float(m.lam_c(theta, r)[0])

np.savez(os.path.join(DATA_DIR, 'figD1.npz'), theta=theta, r=r, lam_line=lam_line, lam_mc=lam_mc,
         rho_I_ba=rho_I_ba, rho_I_mc=rho_I_mc, rho_I_mc_std=rho_I_mc_std, rho_I_er=rho_I_er,
         lam_c_ba=lam_c_ba, lam_c_er=lam_c_er, Lambda_max=mb.Lambda_max)

print("\n================ BA summary (Fig. D.1)================")
print(f"N = {mb.N}, m = {mb.m_BA}, <k> = {mb.k.mean():.3f}, k_max = {int(mb.k.max())}, Λ_max(B) = {mb.Lambda_max:.3f}")
print(f"r = {r:g}, θ = {theta}: λ_c^BA (Eq. A.8) = {lam_c_ba:.4f},  λ_c^ER (Eq. 19) = {lam_c_er:.4f}")
print(f"           max |MMCA - MC| = {np.max(np.abs(np.interp(lam_mc, lam_line, rho_I_ba) - rho_I_mc)):.4f}, "
      f"max MC std = {rho_I_mc_std.max():.4f}")
print(f"           λ = {lam_line[-1]:.2f}: BA ρ^I = {rho_I_ba[-1]:.4f}, ER ρ^I = {rho_I_er[-1]:.4f}")

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'stix',
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 12,
    'figure.dpi': 300
})

fig, ax = plt.subplots(figsize=(5.2, 4.5), dpi=300)
ax.plot(lam_line, rho_I_er, color='#7f7f7f', linestyle='--', linewidth=1.6, label='ER: MMCA', zorder=1)
ax.axvline(lam_c_er, color='#7f7f7f', linestyle=':', linewidth=1.3, label=r'$\lambda_c^{\mathrm{ER}}$', zorder=1)
ax.axvline(lam_c_ba, color='#d62728', linestyle=':', linewidth=1.3, label=r'$\lambda_c^{\mathrm{BA}}$', zorder=1)
ax.plot(lam_line, rho_I_ba, linestyle='', marker='o', color='#d62728',
        markerfacecolor='none', markersize=8, markeredgewidth=1.2, label='BA: MMCA', zorder=2)
ax.errorbar(lam_mc, rho_I_mc, yerr=rho_I_mc_std, fmt='s', color='black',
            markerfacecolor='none', markersize=7, markeredgewidth=1.0, elinewidth=1.0, capsize=2,
            label='BA: MC', zorder=3)
ax.set_xlabel(r'$\lambda$')
ax.set_ylabel(r'$\rho^I(\infty)$')
ax.set_xlim(0.0, 0.70)
ax.set_ylim(-0.02, 0.50)
ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_title(rf'$\theta={theta},\ r={r:g}$', loc='left', pad=8)
for spine in ['top', 'right', 'bottom', 'left']:
    ax.spines[spine].set_linewidth(1.0)
ax.tick_params(axis='both', which='major', length=0, width=1.0, direction='in', top=True, right=True)
h, l = ax.get_legend_handles_labels()
order = [3, 4, 0, 2, 1]
ax.legend([h[i] for i in order], [l[i] for i in order], loc='lower right', frameon=False, fontsize=11)
ns.save(fig, 'figD1', FIG_DIR)
print("\n>>> Saved figures/figD1.png / figD1.pdf")
