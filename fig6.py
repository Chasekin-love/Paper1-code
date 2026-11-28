import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

r = 2.0

print("1. θ-λ heatmap (30 × 30) ...")
grid_size = 30
theta_hm = np.linspace(0.0, 1.0, grid_size)
lambda_hm = np.linspace(0.0, 0.5, grid_size)
rho_I_hm = m.mmca_steady(lambda_hm[:, None], theta_hm[None, :], r)[0]
lam_c, sigma_bar = m.lam_c(theta_hm, r)

print("2. Slices at fixed λ ...")
theta_slices = np.linspace(0.0, 1.0, 80)
rho_I_025 = m.mmca_steady(0.25, theta_slices, r)[0]
rho_I_040 = m.mmca_steady(0.40, theta_slices, r)[0]

np.savez(os.path.join(DATA_DIR, 'fig6.npz'), r=r, theta_hm=theta_hm, lambda_hm=lambda_hm, rho_I_hm=rho_I_hm,
         lam_c=lam_c, sigma_bar=sigma_bar, theta_slices=theta_slices, rho_I_025=rho_I_025, rho_I_040=rho_I_040)
k1, k2 = int(np.argmin(rho_I_025)), int(np.argmin(rho_I_040))
print(f"λc(θ) ∈ [{lam_c.min():.4f}, {lam_c.max():.4f}]")
print(f"θ1* (λ = 0.25) = {theta_slices[k1]:.3f}, ρ^I = {rho_I_025[k1]:.4f}")
print(f"θ2* (λ = 0.40) = {theta_slices[k2]:.3f}, ρ^I = {rho_I_040[k2]:.4f}")

ns.apply_style()

W, H = ns.FIG_W * 0.84, 2.85
s_in, b_in = 2.05, 0.55
fig = plt.figure(figsize=(W, H))
def box(x_in, w_in):
    return [x_in / W, b_in / H, w_in / W, s_in / H]
ax = fig.add_axes(box(0.62, s_in))
cax = fig.add_axes(box(0.62 + s_in + 0.08, 0.09))
ax2 = fig.add_axes(box(0.62 + s_in + 1.2, s_in))

TH, LA = np.meshgrid(theta_hm, lambda_hm)
cf = ax.contourf(TH, LA, rho_I_hm, levels=np.linspace(0, 0.35, 50), cmap=ns.CMAP_HEAT, extend='max')
ax.plot(theta_hm, lam_c, color=ns.C_THRESHOLD, ls=(0, (4, 2)), lw=1.4)
ns.heat_axes(ax)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.5)
ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 0.51, 0.1))
ax.set_xlabel(r'$\theta$'); ax.set_ylabel(r'$\lambda$')
ns.panel_title(ax, '(a)')
cb = fig.colorbar(cf, cax=cax, extendrect=True)
cb.set_ticks(np.arange(0, 0.351, 0.05)); cb.outline.set_linewidth(0.6)
cb.ax.tick_params(width=0.6, length=0)
cb.ax.set_title(r'$\rho^I(\infty)$', fontsize=10.5, pad=4)

for lam, y, mk, ls in [(0.25, rho_I_025, 'o', '-'), (0.40, rho_I_040, '^', (0, (4, 2)))]:
    ax2.plot(theta_slices, y, color=ns.LAM_COLORS[lam], lw=1.3, ls=ls, marker=mk, ms=3.6, markevery=5,
             mfc=ns.LAM_COLORS[lam], mec='white', mew=0.5, label=rf'$\lambda = {lam:.2f}$')
    k = int(np.argmin(y))
    ax2.plot(theta_slices[k], y[k], 'o', ms=5, mfc=ns.C_BLACK, mec='white', mew=0.6, zorder=6)
    lab = r'$\theta_1^*$' if lam == 0.25 else r'$\theta_2^*$'
    off = (6, -9) if lam == 0.25 else (0, 7)
    ax2.annotate(lab, (theta_slices[k], y[k]), xytext=off, textcoords='offset points',
                 ha='left' if lam == 0.25 else 'center', va='top' if lam == 0.25 else 'bottom', fontsize=10)
ax2.set_xlim(0, 1); ax2.set_ylim(0.1, 0.35)
ax2.set_xticks(np.arange(0, 1.01, 0.2)); ax2.set_yticks(np.arange(0.1, 0.351, 0.05))
ax2.set_xlabel(r'$\theta$'); ax2.set_ylabel(r'$\rho^I(\infty)$')
ns.panel_title(ax2, '(b)')
ax2.legend(loc='lower right')

ns.save(fig, 'fig6', FIG_DIR)
print("Saved figures/fig6.png / fig6.pdf")
