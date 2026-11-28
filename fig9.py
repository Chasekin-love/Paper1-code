import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

sigma_A_list = [0.7, 0.5, 0.3]
lambda_list = [0.14, 0.25, 0.35]
grid_size = 45

theta_range = np.linspace(0.0, 1.0, grid_size)
r_range = np.linspace(1.0, 4.0, grid_size)
TH, RR = np.meshgrid(theta_range, r_range)

print(">>> Computing the 3x3 heatmaps over σ_A and λ ...")
lam_c = np.zeros((len(sigma_A_list), grid_size, grid_size))
rho_I = np.zeros((len(sigma_A_list), len(lambda_list), grid_size, grid_size))
for row, sigma_A in enumerate(sigma_A_list):
    sigma_row = m.sigma.copy()
    sigma_row[m.A] = sigma_A
    print(f">>> σ_A = {sigma_A}: outbreak threshold and steady-state ρ^I(∞) ...")
    lam_c[row] = m.lam_c(TH, RR, sigma=sigma_row)[0]
    for col, lam in enumerate(lambda_list):
        rho_I[row, col] = m.mmca_steady(lam, TH, RR, sigma=sigma_row)[0]

np.savez(os.path.join(DATA_DIR, 'fig9.npz'), sigma_A_list=sigma_A_list, lambda_list=lambda_list,
         theta_range=theta_range, r_range=r_range, lam_c=lam_c, rho_I=rho_I)

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 20,
                     'mathtext.fontset': 'stix'})
fig, axes = plt.subplots(3, 3, figsize=(20, 16), dpi=400)
plt.subplots_adjust(wspace=0.0, hspace=0.48)
axes = axes.flatten()
TITLE_Y = 1.06

panel_idx = 0
for row, sigma_A in enumerate(sigma_A_list):
    for col, lam in enumerate(lambda_list):
        ax = axes[panel_idx]

        if col == 0:
            vmin_current, vmax_current = 0.0, 0.15
            tick_values = np.arange(0.0, 0.15 + 1e-9, 0.05)
        else:
            vmin_current, vmax_current = 0.1, 0.35
            tick_values = np.arange(0.1, 0.35 + 1e-9, 0.05)
        levels = np.linspace(vmin_current, vmax_current, 60)

        cf = ax.contourf(TH, RR, np.clip(rho_I[row, col], vmin_current, vmax_current), levels=levels, cmap='jet')

        try:
            ax.contour(TH, RR, lam_c[row], levels=[lam], colors='red', linestyles='--', linewidths=2.5)
        except ValueError:
            pass

        ax.set_xlabel(r'$\theta$', fontsize=22)
        ax.set_ylabel(r'$r$', fontsize=22)
        ax.tick_params(axis='both', which='major', labelsize=21, direction='in', length=0, width=1.5, top=True, right=True)
        ax.tick_params(axis='x', rotation=90)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for spine in ['top', 'bottom', 'left', 'right']:
            ax.spines[spine].set_linewidth(1.5)

        ax.set_box_aspect(1)

        ax.apply_aspect()
        box = ax.get_position()
        cax = fig.add_axes([box.x1 + 0.06 * box.width, box.y0, 0.06 * box.width, box.height])
        cbar = fig.colorbar(cf, cax=cax, drawedges=True)
        cbar.ax.tick_params(labelsize=20, direction='in', length=0)
        cbar.ax.text(0.5, TITLE_Y, r'$\rho^I(\infty)$', transform=blended_transform_factory(cax.transAxes, ax.transAxes),
                     fontsize=20, ha='center', va='baseline')
        cbar.set_ticks(tick_values)
        cbar.dividers.set_linewidth(0.3)
        cbar.dividers.set_color('gray')
        cbar.dividers.set_alpha(0.3)

        ax.text(-0.02, TITLE_Y, rf'({chr(97 + row)}{col + 1}) $\lambda = {lam}$, $\sigma_A = {sigma_A}$',
                transform=ax.transAxes, fontsize=20, ha='left', va='baseline', fontweight='bold')

        panel_idx += 1

axes[0].plot([], [], color='red', linestyle='--', linewidth=2.5, label='Theoretical Threshold')
axes[0].legend(loc='lower right', fontsize=10, framealpha=0.9, edgecolor='gray')

ns.save(fig, 'fig9', FIG_DIR)
print("Saved figures/fig9.png / fig9.pdf")
