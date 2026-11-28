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

lam_range_global = np.linspace(0, 0.6, 40)
theta_range = np.linspace(0.01, 0.99, 50)

print(">>> [1/2] Searching θ* ...")
rho_I_noAIGC = m.mmca_steady(lam_range_global, 0.0, r, aigc=False)[0]
rho_I_grid = m.mmca_steady(lam_range_global[:, None], theta_range[None, :], r)[0]

theta_star_lower, theta_star_upper, theta_star_mean, rho_I_min = [], [], [], []
for rho_I_row in rho_I_grid:
    min_I = np.min(rho_I_row)
    rho_I_min.append(min_I)
    tol = max(1e-4, min_I * 0.005)
    best_thetas = theta_range[rho_I_row <= min_I + tol]
    theta_star_lower.append(np.min(best_thetas))
    theta_star_upper.append(np.max(best_thetas))
    theta_star_mean.append(np.mean(best_thetas))

print(">>> [2/2] Composite protective efficacy σ̄(∞) ...")
lam_range_zoom = np.linspace(0.30, 0.60, 40)
theta_list = [0.2, 0.5, 0.8]
_, rho_zoom = m.mmca_steady(lam_range_zoom[None, :], np.array(theta_list)[:, None], r)
sigma_bar = m.composite_sigma(rho_zoom)

np.savez(os.path.join(DATA_DIR, 'fig7.npz'), r=r, lam_range_global=lam_range_global, theta_range=theta_range,
         rho_I_grid=rho_I_grid, theta_star_lower=theta_star_lower, theta_star_upper=theta_star_upper,
         theta_star_mean=theta_star_mean, rho_I_min=rho_I_min, rho_I_noAIGC=rho_I_noAIGC,
         lam_range_zoom=lam_range_zoom, theta_list=theta_list, sigma_bar=sigma_bar)

ns.apply_style()
ROW_H = 2.55
lam = lam_range_global

fig, axes = plt.subplots(1, 3, figsize=(ns.FIG_W, ROW_H), layout='constrained')
fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
ax = axes[0]
ax.fill_between(lam, theta_star_lower, theta_star_upper, color=ns.C_OPT, alpha=0.16, lw=0,
                label=r'Range of $\theta^*$')
ax.plot(lam, theta_star_mean, color=ns.C_OPT, lw=1.4, label=r'Mean of $\theta^*$')
ax.set_xlim(0, 0.6); ax.set_ylim(0, 1)
ax.set_xticks(np.arange(0, 0.61, 0.1)); ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel(r'$\theta^*$')
ax.legend(loc='upper right')

ax = axes[1]
ax.fill_between(lam, rho_I_min, rho_I_noAIGC, color=ns.C_OPT, alpha=0.12, lw=0)
ax.plot(lam, rho_I_noAIGC, color=ns.C_NOAIGC, lw=1.3, ls=(0, (4, 2)), label='No AIGC')
ax.plot(lam, rho_I_min, color=ns.C_OPT, lw=1.4, label=r'$\theta = \theta^*$')
ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.4)
ax.set_xticks(np.arange(0, 0.61, 0.1)); ax.set_yticks(np.arange(0, 0.41, 0.1))
ax.set_ylabel(r'$\rho^I(\infty)$')
ax.legend(loc='lower right')

ax = axes[2]
sty = {0.2: ('^', (0, (4, 2))), 0.5: ('s', '-'), 0.8: ('o', (0, (5, 1.5, 1, 1.5)))}
for j, theta in enumerate(theta_list):
    mk, ls = sty[theta]
    ax.plot(lam_range_zoom, sigma_bar[j], color=ns.THETA3[theta], lw=1.3, ls=ls, marker=mk, ms=3.6,
            markevery=4, mfc=ns.THETA3[theta], mec='white', mew=0.5, label=rf'$\theta = {theta}$')
ax.set_xlim(0.3, 0.6); ax.set_ylim(0.33, 0.70)
ax.set_xticks(np.arange(0.30, 0.61, 0.05)); ax.set_yticks(np.arange(0.35, 0.66, 0.1))
ax.set_ylabel(r'$\bar{\sigma}(\infty)$')
ax.legend(loc='upper left')
for i, a in enumerate(axes):
    a.set_xlabel(r'$\lambda$'); a.set_box_aspect(0.82)
    ns.panel_title(a, f'({"abc"[i]})')
ns.save(fig, 'fig7', FIG_DIR)
print("Saved figures/fig7.png / fig7.pdf")
