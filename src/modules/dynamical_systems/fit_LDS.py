"""
Linear Dynamical System (LDS) 

The LDS (also called a Kalman filter model or GPFA-like state space model) is:

    Latent dynamics:   x_t = A @ x_{t-1} + w_t,    w_t ~ N(0, Q)
    Observation model: y_t = C @ x_t   + v_t,    v_t ~ N(0, R)

Where:
    x_t : latent state (low-dim, e.g. 10-D)
    y_t : observed firing rates (96 channels)
    A   : state transition matrix (latent_dim x latent_dim)
    C   : loading/emission matrix (emission_dim x latent_dim)
    Q   : process noise covariance
    R   : observation noise covariance (often diagonal)

Fitting is done via Expectation-Maximization (EM):
    E-step: Kalman smoother to infer p(x_t | y_{1:T})
    M-step: closed-form updates for A, C, Q, R

Dependencies:
    pip install numpy scipy matplotlib scikit-learn
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve, lstsq
from sklearn.decomposition import PCA

# ─────────────────────────────────────────────
# 2. Kalman Smoother (E-step)
# ─────────────────────────────────────────────

def kalman_smoother(Y, A, C, Q, R, mu0, S0):
    """
    Run Kalman filter + RTS smoother on a single obs.

    Parameters
    ----------
    Y : (T, n_obs) observations
    A, C, Q, R : LDS parameters
    mu0, S0    : initial state mean and covariance

    Returns
    -------
    mu_smooth  : (T, latent_dim) smoothed means
    S_smooth   : (T, latent_dim, latent_dim) smoothed covariances
    Scross     : (T-1, latent_dim, latent_dim) E[x_t x_{t-1}^T] cross-covariances
    ll         : float, log-likelihood
    """
    T, n_obs   = Y.shape
    latent_dim = A.shape[0]

    # Storage
    mu_filt = np.zeros((T, latent_dim))
    S_filt  = np.zeros((T, latent_dim, latent_dim))
    mu_pred = np.zeros((T, latent_dim))
    S_pred  = np.zeros((T, latent_dim, latent_dim))
    ll = 0.0

    # ── Forward pass (Kalman filter) ──
    mu = mu0.copy()
    S  = S0.copy()

    for t in range(T):
        # Predict
        if t == 0:
            mu_p = mu0
            S_p  = S0
        else:
            mu_p = A @ mu_filt[t-1]
            S_p  = A @ S_filt[t-1] @ A.T + Q

        mu_pred[t] = mu_p
        S_pred[t]  = S_p

        # Innovation
        innov  = Y[t] - C @ mu_p
        S_innov = C @ S_p @ C.T + R

        # Log-likelihood contribution
        sign, logdet = np.linalg.slogdet(S_innov)
        ll += -0.5 * (n_obs * np.log(2*np.pi) + logdet +
                      innov @ np.linalg.solve(S_innov, innov))

        # Kalman gain
        K = S_p @ C.T @ np.linalg.inv(S_innov)

        # Update
        mu_filt[t] = mu_p + K @ innov
        S_filt[t]  = (np.eye(latent_dim) - K @ C) @ S_p

    # ── Backward pass (RTS smoother) ──
    mu_smooth = mu_filt.copy()
    S_smooth  = S_filt.copy()
    Scross    = np.zeros((T-1, latent_dim, latent_dim))

    for t in range(T-2, -1, -1):
        G = S_filt[t] @ A.T @ np.linalg.inv(S_pred[t+1])
        mu_smooth[t] = mu_filt[t] + G @ (mu_smooth[t+1] - mu_pred[t+1])
        S_smooth[t]  = S_filt[t]  + G @ (S_smooth[t+1] - S_pred[t+1]) @ G.T
        Scross[t]    = G @ S_smooth[t+1] + np.outer(mu_smooth[t], mu_smooth[t+1])

    return mu_smooth, S_smooth, Scross, ll


# ─────────────────────────────────────────────
# 3. EM Algorithm
# ─────────────────────────────────────────────

def fit_lds_em(Y_all, latent_dim=10, n_iters=50, verbose=True):
    """
    Fit LDS to multi-obs Utah array data via Expectation-Maximization.

    Parameters
    ----------
    Y_all      : (n_obs, T, emission_dim)
    latent_dim : dimensionality of latent space
    n_iters    : number of EM iterations

    Returns
    -------
    params : dict with fitted A, C, Q, R, mu0, S0
    lls    : list of log-likelihoods per iteration
    X_smooth_all : (n_obs, T, latent_dim) smoothed latent trajectories
    """
    n_obs, T, n_obs = Y_all.shape
    rng = np.random.default_rng(0)

    # ── Initialize parameters via PCA ──
    Y_flat = Y_all.reshape(-1, n_obs)  # (n_obs*T, emission_dim)
    pca = PCA(n_components=latent_dim)
    X_init = pca.fit_transform(Y_flat).reshape(n_obs, T, latent_dim)

    C  = pca.components_.T                          # (n_obs, latent_dim)
    R  = np.diag(np.var(Y_flat - pca.inverse_transform(
                 pca.transform(Y_flat)), axis=0))   # diagonal residual var
    A  = 0.9 * np.eye(latent_dim)                   # conservative init
    Q  = 0.1 * np.eye(latent_dim)
    mu0 = np.zeros(latent_dim)
    S0  = np.eye(latent_dim)

    lls = []

    for iteration in range(n_iters):
        # ────── E-step: run smoother on all obss ──────
        Ex   = np.zeros((n_obs, T, latent_dim))         # E[x_t]
        Exx  = np.zeros((n_obs, T, latent_dim, latent_dim))  # E[x_t x_t^T]
        Exxp = np.zeros((n_obs, T-1, latent_dim, latent_dim)) # E[x_t x_{t-1}^T]
        total_ll = 0.0

        for obs in range(n_obs):
            mu_s, S_s, Scross, ll = kalman_smoother(
                Y_all[obs], A, C, Q, R, mu0, S0
            )
            Ex[obs]   = mu_s
            Exx[obs]  = S_s + np.einsum('ti,tj->tij', mu_s, mu_s)
            Exxp[obs] = Scross  # already E[x_t x_{t-1}^T]
            total_ll   += ll

        lls.append(total_ll)
        if verbose and (iteration % 10 == 0 or iteration == n_iters - 1):
            print(f"  Iter {iteration+1:3d}/{n_iters} | LL = {total_ll:.2f}")

        # ────── M-step: closed-form parameter updates ──────

        # Sum sufficient statistics across obss and time
        sum_Exx_1toT   = Exx[:, 1:].sum(axis=(0,1))   # sum_{t=2}^T E[x_t x_t^T]
        sum_Exx_0toTm1 = Exx[:, :-1].sum(axis=(0,1))  # sum_{t=1}^{T-1} E[x_{t-1} x_{t-1}^T]
        sum_Exxp       = Exxp.sum(axis=(0,1))          # sum E[x_t x_{t-1}^T]
        sum_Exx_all    = Exx.sum(axis=(0,1))            # sum over all t

        # Update A: A = (sum E[x_t x_{t-1}^T]) @ (sum E[x_{t-1} x_{t-1}^T])^{-1}
        A = sum_Exxp @ np.linalg.inv(sum_Exx_0toTm1)

        # Update Q
        N_trans = n_obs * (T - 1)
        Q = (sum_Exx_1toT - A @ sum_Exxp.T) / N_trans
        Q = (Q + Q.T) / 2 + 1e-6 * np.eye(latent_dim)  # symmetrize + regularize

        # Update C: C = (sum Y_t E[x_t]^T) @ (sum E[x_t x_t^T])^{-1}
        YEx = np.einsum('nti,ntj->ij', Y_all, Ex)  # (n_obs, latent_dim)
        C = YEx @ np.linalg.inv(sum_Exx_all)

        # Update R (diagonal)
        N_obs = n_obs * T
        R_full = (np.einsum('nti,ntj->ij', Y_all, Y_all) - C @ YEx.T) / N_obs
        R = np.diag(np.diag(R_full))  # keep diagonal
        R = np.maximum(R, 1e-4 * np.eye(n_obs))  # numerical floor

        # Update initial state
        mu0 = Ex[:, 0].mean(axis=0)
        S0  = (Exx[:, 0].mean(axis=0) - np.outer(mu0, mu0))
        S0  = (S0 + S0.T) / 2 + 1e-6 * np.eye(latent_dim)

    params = dict(A=A, C=C, Q=Q, R=R, mu0=mu0, S0=S0)
    return params, lls, Ex  # Ex = smoothed latent trajectories


# ─────────────────────────────────────────────
# 4. Visualization
# ─────────────────────────────────────────────

def plot_results(Y_all, X_true, X_smooth, lls, params_true, params_fit):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('LDS fit to 96-ch Utah Array (Motor Cortex)', fontsize=14, fontweight='bold')
    colors = plt.cm.viridis(np.linspace(0, 1, Y_all.shape[0]))

    # ── (1) EM log-likelihood convergence ──
    ax = axes[0, 0]
    ax.plot(lls, 'k-o', ms=3)
    ax.set_xlabel('EM Iteration')
    ax.set_ylabel('Log-Likelihood')
    ax.set_title('EM Convergence')
    ax.grid(True, alpha=0.3)

    # ── (2) Raw Utah array raster (obs 0) ──
    ax = axes[0, 1]
    im = ax.imshow(Y_all[0].T, aspect='auto', cmap='RdYlBu_r',
                   origin='lower', interpolation='nearest')
    ax.set_xlabel('Time bin')
    ax.set_ylabel('Channel')
    ax.set_title('Utah Array Activity (obs 1)')
    plt.colorbar(im, ax=ax, label='Firing rate')

    # ── (3) True vs fitted eigenvalue spectrum of A ──
    ax = axes[0, 2]
    eigs_true = np.linalg.eigvals(params_true['A'])
    eigs_fit  = np.linalg.eigvals(params_fit['A'])
    theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3, lw=1)
    ax.scatter(eigs_true.real, eigs_true.imag, c='steelblue', s=60,
               label='True', zorder=3, edgecolors='k', lw=0.5)
    ax.scatter(eigs_fit.real,  eigs_fit.imag,  c='tomato',    s=60,
               label='Fitted', zorder=3, marker='^', edgecolors='k', lw=0.5)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.axhline(0, c='gray', lw=0.5); ax.axvline(0, c='gray', lw=0.5)
    ax.set_title('Eigenspectrum of A\n(unit circle = stability boundary)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # ── (4) True latent trajectories (dim 0 vs 1) ──
    ax = axes[1, 0]
    for obs in range(min(20, X_true.shape[0])):
        ax.plot(X_true[obs, :, 0], X_true[obs, :, 1],
                alpha=0.4, lw=0.8, color=colors[obs])
    ax.set_title('True Latent Trajectories\n(dim 0 vs 1)')
    ax.set_xlabel('Latent dim 0'); ax.set_ylabel('Latent dim 1')
    ax.grid(True, alpha=0.2)

    # ── (5) Inferred latent trajectories ──
    ax = axes[1, 1]
    for obs in range(min(20, X_smooth.shape[0])):
        ax.plot(X_smooth[obs, :, 0], X_smooth[obs, :, 1],
                alpha=0.4, lw=0.8, color=colors[obs])
    ax.set_title('Inferred Latent Trajectories\n(smoothed, dim 0 vs 1)')
    ax.set_xlabel('Latent dim 0'); ax.set_ylabel('Latent dim 1')
    ax.grid(True, alpha=0.2)

    # ── (6) Single obs: true vs inferred latent (dim 0) ──
    ax = axes[1, 2]
    t_axis = np.arange(X_true.shape[1])
    ax.plot(t_axis, X_true[0, :, 0],   'steelblue', lw=2,   label='True x₀')
    ax.plot(t_axis, X_smooth[0, :, 0], 'tomato',    lw=1.5, ls='--', label='Inferred x₀')
    ax.plot(t_axis, X_true[0, :, 1],   'seagreen',  lw=2,   label='True x₁')
    ax.plot(t_axis, X_smooth[0, :, 1], 'orange',    lw=1.5, ls='--', label='Inferred x₁')
    ax.set_title('obs 1: True vs Inferred Latent')
    ax.set_xlabel('Time bin')
    ax.set_ylabel('Latent state value')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig('lds_utah_array_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Figure saved to lds_utah_array_results.png")


# ─────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=== Simulating 96-channel Utah array data ===")
    Y_all, X_true, params_true = simulate_utah_array(
        emission_dim=96,
        latent_dim=10,
        n_obs=50,
        T=100,
    )
    print(f"  Data shape: {Y_all.shape}  (obss x time x channels)")

    print("\n=== Fitting LDS via EM ===")
    params_fit, lls, X_smooth = fit_lds_em(
        Y_all,
        latent_dim=10,
        n_iters=50,
        verbose=True
    )

    print("\n=== Parameter recovery ===")
    # Compare eigenvalue magnitudes as a rough check
    eigs_true = np.sort(np.abs(np.linalg.eigvals(params_true['A'])))[::-1]
    eigs_fit  = np.sort(np.abs(np.linalg.eigvals(params_fit['A'])))[::-1]
    print(f"  True |eig(A)|: {eigs_true[:5].round(3)}")
    print(f"  Fit  |eig(A)|: {eigs_fit[:5].round(3)}")

    print("\n=== Plotting results ===")
    plot_results(Y_all, X_true, X_smooth, lls, params_true, params_fit)
