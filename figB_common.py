import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nature_style as ns
import model as m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def run_theta_lambda(mapping, name):
    r = 2.0
    print(f"=== {name}: {mapping} mapping, r = {r:g} ===")

    grid_size = 30
    theta_hm = np.linspace(0.0, 1.0, grid_size)
    lambda_hm = np.linspace(0.0, 0.45, grid_size)
    print("1. θ-λ heatmap (MMCA) ...")
    rho_I_hm = m.mmca_steady(lambda_hm[:, None], theta_hm[None, :], r, mapping=mapping)[0]
    lam_c, _ = m.lam_c(theta_hm, r, mapping=mapping)

    print("2. θ slices ...")
    theta_slices = np.linspace(0.0, 1.0, 80)
    lambda_list = [0.30, 0.35, 0.40]
    rho_I_slices = m.mmca_steady(np.array(lambda_list)[:, None], theta_slices[None, :], r, mapping=mapping)[0]

    np.savez(os.path.join(DATA_DIR, f'{name}.npz'), mapping=mapping, r=r, theta_hm=theta_hm, lambda_hm=lambda_hm,
             rho_I_hm=rho_I_hm, lam_c=lam_c, theta_slices=theta_slices, lambda_list=lambda_list,
             rho_I_slices=rho_I_slices)

    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.sans-serif': ['Times New Roman'],
        'mathtext.fontset': 'stix',
        'font.size': 15,
        'axes.labelsize': 18,
        'axes.titlesize': 18,
        'legend.fontsize': 14,
        'figure.dpi': 300
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})
    plt.subplots_adjust(wspace=0.15)

    ax1 = axes[0]
    TH, LA = np.meshgrid(theta_hm, lambda_hm)
    vmax_val = max(np.max(rho_I_hm), np.max(rho_I_slices)) * 1.05
    levels = np.linspace(0, 0.35, 50)
    cf = ax1.contourf(TH, LA, rho_I_hm, levels=levels, cmap='jet', vmin=0, vmax=0.35, extend='max')

    ax1.plot(theta_hm, lam_c, color='red', linestyle='--', linewidth=2.5)

    ax1.set_title(r'(a)', fontsize=17, fontweight='bold', pad=12, loc='left')
    ax1.set_xlabel(r'$\theta$')
    ax1.set_ylabel(r'$\lambda$')
    ax1.set_xlim(0.0, 1.0); ax1.set_ylim(0.05, 0.45)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.05, 0.15, 0.25, 0.35, 0.45])

    for spine in ['top', 'bottom', 'left', 'right']: ax1.spines[spine].set_linewidth(1.2)
    ax1.tick_params(axis='both', which='major', direction='in', length=0, width=0, top=True, right=True)
    ax1.tick_params(axis='x', labelrotation=90)

    cbar = fig.colorbar(cf, ax=ax1, pad=0.03, extendrect=True)
    cbar.ax.set_title(r'$\rho^I(\infty)$', fontsize=15)
    cbar.set_ticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])

    ax2 = axes[1]
    img_lw = 3.0
    colors = ['#E74C3C', '#2C3E50', '#3498DB']

    for idx, lam in enumerate(lambda_list):
        ax2.plot(theta_slices, rho_I_slices[idx], color=colors[idx], linewidth=img_lw, label=fr'$\lambda={lam}$')

    ax2.set_title(r'(b)', fontsize=17, fontweight='bold', pad=12, loc='left')
    ax2.set_xlabel(r'$\theta$')
    ax2.set_ylabel(r'$\rho^I(\infty)$')
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    if vmax_val <= 0.16:
        ax2.set_ylim(0.0, 0.15)
        ax2.set_yticks([0.0, 0.03, 0.06, 0.09, 0.12, 0.15])
    elif vmax_val <= 0.26:
        ax2.set_ylim(0.0, 0.25)
        ax2.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    else:
        ax2.set_ylim(0.0, 0.40)
        ax2.set_yticks([0.0, 0.10, 0.20, 0.30, 0.40])

    for spine in ['top', 'bottom', 'left', 'right']: ax2.spines[spine].set_linewidth(1.2)
    ax2.tick_params(axis='both', which='major', direction='in', length=0, width=0, top=True, right=True)
    ax2.tick_params(axis='x', labelrotation=90)
    ax2.legend(loc='lower right', framealpha=0.95, edgecolor='gray', handlelength=1.5)

    ns.save(fig, name, FIG_DIR)
    print(f"Saved figures/{name}.png / {name}.pdf")


def run_theta_r(mapping, name, threshold_panels):
    lambda_list = [0.15, 0.25, 0.35]
    grid_size = 45
    theta_range = np.linspace(0.0, 1.0, grid_size)
    r_range = np.linspace(1.0, 4.0, grid_size)
    TH, RR = np.meshgrid(theta_range, r_range)

    print(f"=== {name}: {mapping} mapping ===")
    print(">>> Outbreak threshold over (θ, r) ...")
    lam_c = m.lam_c(TH, RR, mapping=mapping)[0]
    rho_I = np.zeros((len(lambda_list), grid_size, grid_size))
    for col, lam in enumerate(lambda_list):
        print(f">>> ({chr(97 + col)}) λ = {lam} (MMCA)")
        rho_I[col] = m.mmca_steady(lam, TH, RR, mapping=mapping)[0]

    np.savez(os.path.join(DATA_DIR, f'{name}.npz'), mapping=mapping, lambda_list=lambda_list,
             theta_range=theta_range, r_range=r_range, lam_c=lam_c, rho_I=rho_I)
    print(f"λc(θ, r) ∈ [{lam_c.min():.4f}, {lam_c.max():.4f}]")

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 22,
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.75), dpi=400)
    plt.subplots_adjust(wspace=0.55, left=0.08, right=0.92, top=0.82, bottom=0.18)

    for col, lam in enumerate(lambda_list):
        ax = axes[col]

        if col == 0:
            vmin_current, vmax_current = 0.0, 0.25
            ticks = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
        else:
            vmin_current, vmax_current = 0.0, 0.4
            ticks = np.array([0.0, 0.1, 0.2, 0.3, 0.4])

        levels = np.linspace(vmin_current, vmax_current, 80)
        cf = ax.contourf(TH, RR, rho_I[col], levels=levels, cmap='jet', extend='neither', vmin=vmin_current, vmax=vmax_current)

        in_range = lam_c.min() < lam < lam_c.max()
        has_threshold = col in threshold_panels and in_range
        if col in threshold_panels and not in_range:
            print(f"Note: ({chr(97 + col)}) λ = {lam} is outside the range of λc; no threshold line")
        if col not in threshold_panels and in_range:
            print(f"Note: ({chr(97 + col)}) λ = {lam} is within the range of λc; threshold line not drawn")
        if has_threshold:
            ax.contour(TH, RR, lam_c, levels=[lam], colors='red', linestyles='--', linewidths=2.5)

        ax.set_title(rf'({chr(97 + col)}) $\lambda = {lam}$', loc='left', fontsize=28, pad=16, fontweight='bold')

        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylim(1.0, 4.0)
        ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        ax.set_box_aspect(1)

        ax.set_xlabel(r'$\theta$', fontsize=26)
        ax.set_ylabel(r'$r$', fontsize=26)

        ax.tick_params(axis='x', which='major', labelsize=24, direction='out', length=0, width=0, pad=8, rotation=90)
        ax.tick_params(axis='y', which='major', labelsize=24, direction='out', length=0, width=0, pad=8)
        for spine in ['top', 'bottom', 'left', 'right']:
            ax.spines[spine].set_linewidth(1.8)

        box = ax.get_position()
        cax_width = box.width * 0.05
        cax_pad = box.width * 0.03
        cax = fig.add_axes([box.x1 + cax_pad, box.y0, cax_width, box.height])

        cbar = fig.colorbar(cf, cax=cax, ticks=ticks, drawedges=True)
        cbar.ax.tick_params(labelsize=22, direction='in', length=0, width=0, pad=6)
        cbar.ax.text(0.5, 1.04, r'$\rho^{I}(\infty)$', transform=cbar.ax.transAxes,
                     ha='center', va='bottom', fontsize=26, fontweight='bold')
        cbar.dividers.set_linewidth(0.3)
        cbar.dividers.set_color('gray')
        cbar.dividers.set_alpha(0.3)

        if has_threshold and not any(a.get_legend() for a in axes):
            threshold_handle = Line2D([], [], color='red', linestyle='--', linewidth=2.5,
                                      label='Theoretical Threshold')
            ax.legend(handles=[threshold_handle], loc='lower right', fontsize=12,
                      framealpha=0.9, edgecolor='gray',
                      borderpad=0.35, labelspacing=0.3,
                      handlelength=1.8, handletextpad=0.5)

    ns.save(fig, name, FIG_DIR)
    print(f"Saved figures/{name}.png / {name}.pdf")
