import warnings
import numpy as np
import networkx as nx
import scipy.sparse.linalg as spla
import model as m

N = m.N
m_BA = 4
SEED = 2026
THETA_STAR_TOL = 1e-3

G_ba = nx.barabasi_albert_graph(N, m_BA, seed=SEED)
B = nx.to_scipy_sparse_array(G_ba, format='csr', dtype=float)
k = np.asarray(B.sum(axis=1)).ravel()
Lambda_max = float(spla.eigsh(B, k=1, which='LA', return_eigenvectors=False)[0])
print(f">>> BA network: N = {N}, m = {m_BA}, <k> = {k.mean():.3f}, k_max = {int(k.max())}, "
      f"<k^2>/<k> = {np.mean(k ** 2) / k.mean():.3f}, Λ_max(B) = {Lambda_max:.3f}")


def mmca_ba(lam, theta, r, tol=m.TOL):
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    n = theta.size
    d = m.distance(theta, r)
    p = np.tile(m.rho_0, (n, N, 1))
    p_I = np.full((n, N), m.rho_I_0)
    p_prev, p_I_prev = p.copy(), p_I.copy()
    rho_I_out = np.zeros(n)
    rho_out = np.zeros((n, 4))
    one_minus_sigma = 1.0 - m.sigma

    active = np.arange(n)
    t = 0
    while active.size and t < m.GUARD:
        na = active.size
        p_a, p_I_a = p[active], p_I[active]
        x = np.log1p(-lam * p_I_a[..., None] * one_minus_sigma)
        log_q = (B @ x.transpose(1, 0, 2).reshape(N, -1)).reshape(N, na, 4).transpose(1, 0, 2)
        P_inf_i = -np.expm1(log_q)
        M = m.transition_M(m.fermi_W(m.payoff(d[active], m.P_inf_mf(lam, p_I_a.mean(axis=1)))))
        p_I_new = (1.0 - m.mu) * p_I_a + (1.0 - p_I_a) * np.sum(p_a * P_inf_i, axis=-1)
        p_new = np.einsum('tnx,txy->tny', p_a, M)
        delta = np.maximum(np.abs(p_I_new - p_I_prev[active]).max(axis=1),
                           np.abs(p_new - p_prev[active]).max(axis=(1, 2)))
        p_prev[active], p_I_prev[active] = p_a, p_I_a
        p[active], p_I[active] = p_new, p_I_new
        t += 1
        done = (delta < tol) & (t >= 2)
        if done.any():
            idx = active[done]
            rho_I_out[idx] = 0.5 * (p_I[idx] + p_I_prev[idx]).mean(axis=1)
            rho_out[idx] = 0.5 * (p[idx] + p_prev[idx]).mean(axis=1)
        active = active[~done]
    if active.size:
        warnings.warn(f'BA MMCA: {active.size} parameter points did not converge to tol {tol:g} within {m.GUARD} steps')
        rho_I_out[active] = 0.5 * (p_I[active] + p_I_prev[active]).mean(axis=1)
        rho_out[active] = 0.5 * (p[active] + p_prev[active]).mean(axis=1)
    return rho_I_out, rho_out


def lam_c_ba(theta, r):
    _, sigma_bar = m.lam_c(theta, r)
    return m.mu / ((1.0 - sigma_bar) * Lambda_max)


def theta_star(theta, rho_I):
    j = int(np.argmin(rho_I))
    if rho_I[0] - rho_I[j] < THETA_STAR_TOL:
        return float(theta[0]), float(rho_I[0])
    if j == len(rho_I) - 1:
        return float(theta[j]), float(rho_I[j])
    y0, y1, y2 = rho_I[j - 1], rho_I[j], rho_I[j + 1]
    curv = y0 - 2.0 * y1 + y2
    x = 0.5 * (y0 - y2) / curv if curv > 0 else 0.0
    h = theta[1] - theta[0]
    return float(theta[j] + x * h), float(y1 + 0.5 * x * (y2 - y0) + 0.5 * x * x * curv)
