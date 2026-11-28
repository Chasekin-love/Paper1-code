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
lam = 0.40
theta_list = [0.2, 0.5, 0.8]
T = 100

print(f">>> Cognitive-state time series at λ = {lam} ...")
rho_t = np.array([m.mmca_trajectory(lam, theta, r, T)[0] for theta in theta_list])
np.savez(os.path.join(DATA_DIR, 'fig8.npz'), r=r, lam=lam, theta_list=theta_list, t=np.arange(T + 1), rho_t=rho_t)

ns.apply_style()
ROW_H = 2.55

fig, axes = plt.subplots(1, 3, figsize=(ns.FIG_W, ROW_H), layout='constrained')
fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
t = np.arange(T + 1)
sty = {m.G: (ns.C_UGC, (0, (4, 2)), r'$\rho^G$'), m.A: (ns.C_AIGC, '-', r'$\rho^A$'),
       m.P: (ns.C_PGC, (0, (5, 1.5, 1, 1.5)), r'$\rho^P$')}
for i, (ax, theta) in enumerate(zip(axes, theta_list)):
    for X in (m.G, m.A, m.P):
        c, ls, lab = sty[X]
        ax.plot(t, rho_t[i, :, X], color=c, ls=ls, lw=1.4, label=lab)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 101, 25)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r'$t$'); ax.set_ylabel(r'$\rho$')
    ax.set_box_aspect(0.82)
    ns.panel_title(ax, f'({"abc"[i]})', rf'$\theta = {theta}$')
axes[1].legend(loc='upper right')
ns.save(fig, 'fig8', FIG_DIR)
print("Saved figures/fig8.png / fig8.pdf")
