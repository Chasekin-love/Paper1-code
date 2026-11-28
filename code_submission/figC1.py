import os
import numpy as np
import matplotlib.pyplot as plt
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

lam = 0.35
r = 2.0
grid_size = 50

theta_range = np.linspace(0.0, 1.0, grid_size)
d1_range = np.linspace(0.3, 0.7, grid_size)
d0_range = np.linspace(0.0, 0.2, grid_size)

print(">>> Panel (a): sensitivity to d1 ...")
rho_I_d1 = m.mmca_steady(lam, theta_range[None, :], r, d0=0.2, d1=d1_range[:, None])[0]
print(">>> Panel (b): sensitivity to d0 ...")
rho_I_d0 = m.mmca_steady(lam, theta_range[None, :], r, d0=d0_range[:, None], d1=0.7)[0]

theta_star_d1 = theta_range[np.argmin(rho_I_d1, axis=1)]
theta_star_d0 = theta_range[np.argmin(rho_I_d0, axis=1)]

np.savez(os.path.join(DATA_DIR, 'figC1.npz'), lam=lam, r=r, theta_range=theta_range, d1_range=d1_range,
         d0_range=d0_range, rho_I_d1=rho_I_d1, rho_I_d0=rho_I_d0,
         theta_star_d1=theta_star_d1, theta_star_d0=theta_star_d0)

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 18})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
plt.subplots_adjust(wspace=0.35, left=0.08, right=0.92, top=0.90, bottom=0.18)

vmin_global = 0.1
vmax_global = 0.35
levels = np.linspace(vmin_global, vmax_global, 60)
cb_ticks = np.arange(0.10, 0.35 + 1e-9, 0.05)

panels = [
    (rho_I_d1, d1_range, r'(a) $d_0=0.2$', r'$d_1$', (0.3, 0.7), np.arange(0.3, 0.7 + 1e-9, 0.1)),
    (rho_I_d0, d0_range, r'(b) $d_1=0.7$', r'$d_0$', (0.0, 0.2), np.arange(0.0, 0.2 + 1e-9, 0.05)),
]

for ax, (data, y_range, title, ylabel, ylim, yticks) in zip(axes, panels):
    TH, YY = np.meshgrid(theta_range, y_range)
    cf = ax.contourf(TH, YY, data, levels=levels, cmap='jet', vmin=vmin_global, vmax=vmax_global)

    ax.set_title(title, loc='left', fontsize=18, pad=12, fontname='Times New Roman')

    ax.set_xlabel(r'$\theta$', fontsize=18, fontname='Times New Roman')
    ax.set_ylabel(ylabel, fontsize=18, fontname='Times New Roman')

    ax.set_xlim(0, 1)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_box_aspect(1)

    ax.tick_params(axis='both', which='major', direction='in', length=0, width=1.5, top=True, right=True, labelsize=18)
    ax.tick_params(axis='x', rotation=90)

    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontname('Times New Roman')
        lbl.set_fontsize(18)

    box = ax.get_position()
    cax_width = box.width * 0.05
    cax_pad = box.width * 0.02
    cax = fig.add_axes([box.x1 + cax_pad, box.y0, cax_width, box.height])
    cbar = fig.colorbar(cf, cax=cax, drawedges=True)
    cbar.ax.tick_params(labelsize=18, direction='in', length=0)
    cbar.ax.text(0.5, 1.02, r'$\rho^I(\infty)$', transform=cbar.ax.transAxes,
                 fontsize=18, ha='center', va='bottom', fontname='Times New Roman')
    for lbl in cbar.ax.get_xticklabels() + cbar.ax.get_yticklabels():
        lbl.set_fontname('Times New Roman')
        lbl.set_fontsize(18)
    cbar.set_ticks(cb_ticks)
    cbar.dividers.set_linewidth(0.3)
    cbar.dividers.set_color('gray')
    cbar.dividers.set_alpha(0.3)

    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_linewidth(1.5)

ns.save(fig, 'figC1', FIG_DIR)
print(f"θ* range over d1: {theta_star_d1.min():.3f} - {theta_star_d1.max():.3f}")
print(f"θ* range over d0: {theta_star_d0.min():.3f} - {theta_star_d0.max():.3f}")
print("Saved figures/figC1.png / figC1.pdf")
