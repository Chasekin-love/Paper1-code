import os
import numpy as np
from scipy.interpolate import RectBivariateSpline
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

r = 2.0
theta_hm = np.linspace(0.0, 1.0, 21)
lambda_hm = np.linspace(0.0, 0.5, 21)
theta_sl = np.linspace(0.0, 1.0, 41)
lam_sl = [0.25, 0.40]
rng = np.random.default_rng(mb.SEED)

print(f"\n>>> [1/2] MC on BA: θ-λ heatmap ({len(lambda_hm)}×{len(theta_hm)} points, {m.MC_RUNS} runs per point) ...")
rho_I_hm = np.zeros((len(lambda_hm), len(theta_hm)))
with tqdm(total=rho_I_hm.size) as pbar:
    for i, lam in enumerate(lambda_hm):
        for j, theta in enumerate(theta_hm):
            rho_I_hm[i, j] = m.mc_steady(mb.B, lam, theta, r, rng)[0]
            pbar.update(1)

print("\n>>> [2/2] Individual-level MMCA on BA: slices at fixed λ ...")
rho_I_sl = {lam: np.array([mb.mmca_ba(lam, th, r)[0][0] for th in tqdm(theta_sl, desc=f'λ = {lam}')])
            for lam in lam_sl}
theta_star = {lam: mb.theta_star(theta_sl, rho_I_sl[lam]) for lam in lam_sl}

lam_c_ba = mb.lam_c_ba(theta_hm, r)
lam_c_er = m.lam_c(theta_hm, r)[0]

np.savez(os.path.join(DATA_DIR, 'figD2.npz'), r=r, theta_hm=theta_hm, lambda_hm=lambda_hm, rho_I_hm=rho_I_hm,
         theta_sl=theta_sl, lam_sl=lam_sl, rho_I_sl=np.array([rho_I_sl[lam] for lam in lam_sl]),
         theta_star=np.array([theta_star[lam] for lam in lam_sl]),
         lam_c_ba=lam_c_ba, lam_c_er=lam_c_er, Lambda_max=mb.Lambda_max)

print("\n================ BA summary (Fig. D.2)================")
print(f"r = {r:g}: λ_c^BA (Eq. A.8) ∈ [{lam_c_ba.min():.4f}, {lam_c_ba.max():.4f}], "
      f"λ_c^ER (Eq. 19) ∈ [{lam_c_er.min():.4f}, {lam_c_er.max():.4f}]")
for lam in lam_sl:
    th_s, rho_s = theta_star[lam]
    print(f"r = {r:g}, λ = {lam}: θ*_MMCA = {th_s:.3f} (ρ^I = {rho_s:.4f}), "
          f"ρ^I(θ=1) - ρ^I(θ*) = {rho_I_sl[lam][-1] - rho_s:.4f}")

lam_c_chk = float(mb.lam_c_ba(0.5, r))
below = mb.mmca_ba(0.9 * lam_c_chk, 0.5, r)[0][0]
above = mb.mmca_ba(1.1 * lam_c_chk, 0.5, r)[0][0]
print(f"Threshold check (θ=0.5, r=2): λ_c = {lam_c_chk:.4f}; ρ^I(0.9λ_c) = {below:.2e}, ρ^I(1.1λ_c) = {above:.2e}")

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


def style_axes(ax):
    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(axis='both', which='major', length=0, width=1.0, direction='in', top=True, right=True)


fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})
plt.subplots_adjust(wspace=0.35)

ax1 = axes[0]
theta_fine = np.linspace(0.0, 1.0, 201)
lambda_fine = np.linspace(0.0, 0.5, 201)
rho_I_fine = np.clip(RectBivariateSpline(lambda_hm, theta_hm, rho_I_hm, kx=3, ky=3)(lambda_fine, theta_fine), 0.0, None)
TH, LA = np.meshgrid(theta_fine, lambda_fine)
cf = ax1.contourf(TH, LA, rho_I_fine, levels=np.linspace(0, 0.35, 50), cmap='jet', extend='max')
ax1.plot(theta_hm, lam_c_ba, color='red', linestyle='--', linewidth=2.5, label=r'$\lambda_c^{\mathrm{BA}}$')
ax1.plot(theta_hm, lam_c_er, color='white', linestyle='-.', linewidth=2.0, label=r'$\lambda_c^{\mathrm{ER}}$')
ax1.set_xlabel(r'$\theta$')
ax1.set_ylabel(r'$\lambda$')
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(0.0, 0.5)
ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax1.set_title('(a)', loc='left', fontweight='bold', pad=12)
ax1.legend(loc='upper right', framealpha=0.85, edgecolor='gray', facecolor='#d9d9d9')
style_axes(ax1)
cbar = fig.colorbar(cf, ax=ax1, pad=0.03, extendrect=True)
cbar.ax.set_title(r'$\rho^I(\infty)$', fontsize=14)
cbar.ax.tick_params(length=0)
cbar.set_ticks(np.arange(0.0, 0.36, 0.05))

ax2 = axes[1]
sl_style = {0.25: dict(color='#00A000', marker='o', ls='-', sub='1', off=(8, -10), ha='left', va='top'),
            0.40: dict(color='#0000FF', marker='^', ls='--', sub='2', off=(0, 12), ha='center', va='bottom')}
for lam in lam_sl:
    st = sl_style[lam]
    ax2.plot(theta_sl, rho_I_sl[lam], color=st['color'], linestyle=st['ls'], linewidth=1.8, label=rf'$\lambda={lam:.2f}$')
    th_s, rho_s = theta_star[lam]
    ax2.scatter(th_s, rho_s, color='black', s=40, zorder=6, clip_on=False)
    txt = rf'$\theta_{st["sub"]}^*=0$' if th_s == 0.0 else rf'$\theta_{st["sub"]}^*\approx{th_s:.2f}$'
    ax2.annotate(txt, xy=(th_s, rho_s), xytext=st['off'], textcoords='offset points',
                 ha=st['ha'], va=st['va'], fontsize=13)
all_vals = np.concatenate([rho_I_sl[lam] for lam in lam_sl])
ax2.set_xlabel(r'$\theta$')
ax2.set_ylabel(r'$\rho^I(\infty)$')
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(max(0.0, np.floor(all_vals.min() * 20) / 20 - 0.05), np.ceil(all_vals.max() * 20) / 20 + 0.03)
ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.set_title('(b)', loc='left', fontweight='bold', pad=12)
ax2.legend(loc='upper center', ncol=2, framealpha=0.9, edgecolor='gray', fontsize=12, columnspacing=1.5)
style_axes(ax2)

ns.save(fig, 'figD2', FIG_DIR)
print("\n>>> Saved figures/figD2.png / figD2.pdf")
