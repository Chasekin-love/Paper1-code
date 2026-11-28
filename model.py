import warnings
import numpy as np
import networkx as nx

U, G, A, P = 0, 1, 2, 3
STATES = ('U', 'G', 'A', 'P')

mu = 1.0
phi = 1.0
K = 0.1
d0 = 0.2
d1 = 0.7
k_avg = 8
sigma = np.array([0.0, 0.2, 0.6, 0.8])
N = 5000

rho_0 = np.array([0.90, 0.06, 0.02, 0.02])
rho_0_noAIGC = np.array([0.90, 0.08, 0.00, 0.02])
rho_I_0 = 0.05

TOL = 1e-5
GUARD = 1_000_000

MC_RUNS = 5
MC_WINDOW = 20
MC_TOL = 5e-3
MC_T_MIN = 1000
MC_T_MAX = 5000


def distance(theta, r, d0=d0, d1=d1, mapping='linear'):
    theta, r, d0, d1 = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (theta, r, d0, d1)])
    d_GA = theta ** r * d1
    d_AP = (1.0 - theta) ** r * d1
    d_UA = d0 + d_GA
    d_UP = d0 + d1
    if mapping == 'sqrt':
        d_UA, d_UP = np.sqrt(d_UA), np.sqrt(d_UP)
    elif mapping == 'square':
        d_UA, d_UP = d_UA ** 2, d_UP ** 2
    d = np.zeros(theta.shape + (4, 4))
    d[..., U, G] = d0
    d[..., U, A] = d_UA
    d[..., U, P] = d_UP
    d[..., G, A] = d_GA
    d[..., G, P] = d1
    d[..., A, P] = d_AP
    return d


def P_inf_mf(lam, rho_I, sigma=sigma, k_avg=k_avg):
    lam_rho_I = np.asarray(lam * rho_I, dtype=float)[..., None]
    return 1.0 - (1.0 - (1.0 - sigma) * lam_rho_I) ** k_avg


def payoff(d, P_inf, phi=phi):
    return -d - phi * P_inf[..., None, :]


def fermi_W(Pi, K=K, aigc=True):
    Pi_XX = np.diagonal(Pi, axis1=-2, axis2=-1)[..., :, None]
    W = 1.0 / (1.0 + np.exp(-(Pi - Pi_XX) / K)) * (1.0 - np.eye(4))
    if not aigc:
        W[..., :, A] = 0.0
    return W


def transition_M(W):
    M_XX = np.prod(1.0 - W, axis=-1)
    W_sum = W.sum(axis=-1)
    M = W * ((1.0 - M_XX) / np.where(W_sum > 0, W_sum, 1.0))[..., None]
    return M + M_XX[..., None] * np.eye(4)


def mmca_step(rho, rho_I, lam, d, sigma=sigma, aigc=True):
    P_inf = P_inf_mf(lam, rho_I, sigma)
    M = transition_M(fermi_W(payoff(d, P_inf), aigc=aigc))
    rho_I_new = (1.0 - mu) * rho_I + (1.0 - rho_I) * np.sum(rho * P_inf, axis=-1)
    rho_new = np.einsum('...x,...xy->...y', rho, M)
    return rho_new, rho_I_new


def mmca_steady(lam, theta, r=1.0, d0=d0, d1=d1, sigma=sigma, mapping='linear', aigc=True, tol=TOL):
    lam, theta, r, d0, d1 = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (lam, theta, r, d0, d1)])
    shape = lam.shape
    lam = lam.ravel()
    d = distance(theta.ravel(), r.ravel(), d0.ravel(), d1.ravel(), mapping)
    n = lam.size
    rho = np.tile(rho_0 if aigc else rho_0_noAIGC, (n, 1))
    rho_I = np.full(n, rho_I_0)
    rho_prev, rho_I_prev = rho.copy(), rho_I.copy()
    rho_out, rho_I_out = np.zeros((n, 4)), np.zeros(n)

    active = np.arange(n)
    t = 0
    while active.size and t < GUARD:
        rho_new, rho_I_new = mmca_step(rho[active], rho_I[active], lam[active], d[active], sigma, aigc)
        delta = np.maximum(np.abs(rho_I_new - rho_I_prev[active]),
                           np.abs(rho_new - rho_prev[active]).max(axis=-1))
        rho_prev[active], rho_I_prev[active] = rho[active], rho_I[active]
        rho[active], rho_I[active] = rho_new, rho_I_new
        t += 1
        done = (delta < tol) & (t >= 2)
        idx = active[done]
        rho_out[idx] = 0.5 * (rho[idx] + rho_prev[idx])
        rho_I_out[idx] = 0.5 * (rho_I[idx] + rho_I_prev[idx])
        active = active[~done]
    if active.size:
        warnings.warn(f'MMCA: {active.size} parameter points did not converge to tol {tol:g} within {GUARD} steps')
        rho_out[active] = 0.5 * (rho[active] + rho_prev[active])
        rho_I_out[active] = 0.5 * (rho_I[active] + rho_I_prev[active])
    return rho_I_out.reshape(shape), rho_out.reshape(shape + (4,))


def mmca_trajectory(lam, theta, r=1.0, T=100, d0=d0, d1=d1, sigma=sigma, mapping='linear'):
    d = distance(theta, r, d0, d1, mapping)
    rho, rho_I = rho_0.copy(), rho_I_0
    rho_t, rho_I_t = [rho], [rho_I]
    for _ in range(T):
        rho, rho_I = mmca_step(rho, rho_I, lam, d, sigma)
        rho_t.append(rho)
        rho_I_t.append(rho_I)
    return np.array(rho_t), np.array(rho_I_t)


def composite_sigma(rho, sigma=sigma):
    return rho @ sigma


def lam_c(theta, r=1.0, d0=d0, d1=d1, sigma=sigma, mapping='linear'):
    _, rho_star = mmca_steady(0.0, theta, r, d0, d1, sigma, mapping)
    sigma_bar = composite_sigma(rho_star, sigma)
    return mu / (k_avg * (1.0 - sigma_bar)), sigma_bar


def er_network(N=N, k_avg=k_avg, seed=2024):
    G_er = nx.erdos_renyi_graph(N, k_avg / (N - 1), seed=seed)
    return nx.to_scipy_sparse_array(G_er, format='csr', dtype=float)


def trimmed_mean(x):
    x = np.sort(np.asarray(x), axis=0)
    return x[1:-1].mean(axis=0)


def mc_run(B, lam, theta, r, rng, d0=d0, d1=d1, sigma=sigma, mapping='linear', aigc=True):
    N_nodes = B.shape[0]
    d = distance(theta, r, d0, d1, mapping)
    I = rng.random(N_nodes) < rho_I_0
    X = rng.choice(4, size=N_nodes, p=rho_0 if aigc else rho_0_noAIGC)
    history = []
    t = 0
    while True:
        n_I = B @ I.astype(float)
        p_inf = 1.0 - (1.0 - (1.0 - sigma[X]) * lam) ** n_I
        infected = ~I & (rng.random(N_nodes) < p_inf)
        recovered = I & (rng.random(N_nodes) < mu)
        P_inf = P_inf_mf(lam, I.mean(), sigma)
        M = transition_M(fermi_W(payoff(d, P_inf), aigc=aigc))
        cum = np.cumsum(M[X], axis=1)
        X = np.minimum((rng.random(N_nodes)[:, None] > cum).sum(axis=1), 3)
        I = (I & ~recovered) | infected
        t += 1
        history.append(np.concatenate(([I.mean()], np.bincount(X, minlength=4) / N_nodes)))
        if t >= MC_T_MIN:
            h = np.asarray(history[-2 * MC_WINDOW:])
            if np.max(np.abs(h[MC_WINDOW:].mean(axis=0) - h[:MC_WINDOW].mean(axis=0))) < MC_TOL:
                steady = True
                break
        if t >= MC_T_MAX:
            steady = False
            break
    result = trimmed_mean(history[-MC_WINDOW:])
    return result[0], result[1:], t, steady


def mc_steady(B, lam, theta, r, rng, runs=MC_RUNS, **kw):
    res = [mc_run(B, lam, theta, r, rng, **kw) for _ in range(runs)]
    rho_I = np.array([x[0] for x in res])
    rho = np.array([x[1] for x in res])
    n_bad = sum(not x[3] for x in res)
    if n_bad:
        warnings.warn(f'MC: λ = {lam:g}, θ = {theta:g}, r = {r:g}: {n_bad} runs did not reach the steady-state criterion within {MC_T_MAX} steps')
    ddof = 1 if runs > 1 else 0
    return rho_I.mean(), rho.mean(axis=0), rho_I.std(ddof=ddof), rho.std(axis=0, ddof=ddof)
