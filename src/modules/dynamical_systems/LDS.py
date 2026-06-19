import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from plotly import graph_objects as go
from plotly.colors import sample_colorscale
from dataclasses import dataclass
import os 
from src.modules.utils import draw_trace_3d
from src.modules.dynamical_systems import plot_vector_field as pvf
from src.modules.dynamical_systems import fit_LDS
from dotenv import load_dotenv

load_dotenv()
FIG_PATH = os.getenv('FIG_PATH')


# ----- LDS Fitting routines ---------
def lds_lstsq(X):
    # Obtain dynamics matrix A : least squares to obtain mapping from X_t and X_{t+1} 
    X_t = X[:-1]
    X_tp1 = X[1:]
    A, residuals_A = np.linalg.lstsq(X_t, X_tp1)[:2]
    # estimate process noise -- the variability in obtaining X_{t+1} from X_t with A
    X_tp1_hat = X_t@A
    Q = np.cov(X_tp1 - X_tp1_hat)
    A = A.T # put into X_{t+1} = AX{t} form
    return A, Q, X_tp1_hat

def lds_pca_lstsq(Y, latent_dim, label=None):
    '''
        Simple approximation of PCA + linear dynamics approximation

        Y : np.array with dim (time, neurons)
        latent_dim: number of latent dims
    '''
    # obtain low dim PCA 
    pca_obj = PCA(n_components=latent_dim)
    X = pca_obj.fit_transform(Y)

    A, Q, X_tp1_hat = lds_lstsq(X)

    # Obtain emission matrix C : least squares to obtain mapping from X to Y 
    C, residuals_C = np.linalg.lstsq(X, Y)[:2]
    # estimate emission noise -- the variability in obtaining Y from X with C
    R = np.cov(Y - X@C)
    
    lds = LinearDynamicalSystem(name= label, latent_dim = latent_dim, Y = Y,  X = X, A = A.T)
    return lds

def lds_rrr_lstsq(Y, latent_dim, label=None):
    Y_t = Y[:-1]
    Y_tp1 = Y[1:]
    # full rank linear regression: Y_{t+1} = Y_{t}@A_ols
    A_ols = np.linalg.lstsq(Y_t, Y_tp1, rcond=None)[0]
    # SVD on Y_hat_tp1: Y_{t+1}_hat = US(V^T) 
    Y_tp1_hat = Y_t@A_ols
    U, S, Vh = np.linalg.svd(Y_tp1_hat, full_matrices=False)
    V_r = Vh.T[:, :latent_dim]
    # obtain solution for reduced rank regression: Y_{t+1} = Y_{t}@A_rrr where rank(A_rrr) = latent_dim
    A_rrr = A_ols@V_r@V_r.T
    # obtain projection mapping into low-dim such that X = PY
    P = (A_ols@V_r).T
    X = (P@Y.T).T
    # now that we have projection onto latent space where LDS is captured, obtain A such that X_{t+1} = A@X_{t}
    A, Q, X_tp1_hat = lds_lstsq(X)
    lds = LinearDynamicalSystem(name=label, latent_dim=latent_dim, Y=Y, X=X, A=A)
    return lds

# ----- LDS simulation routines ---------
def sim_wo_noise(init_point, tlen, A, fig=None, color='rgba(0, 255, 0, 1)', plot=0, savefig=0, savefigpath='.', fig_suffix='', push_to_remote=0, remote_path=FIG_PATH, bypass_local=0):
    latent_dim = A.shape[0]
    X_sim = np.zeros((tlen, latent_dim))
    x_t = init_point
    for t in range(tlen):
        # transform into next timepoint state
        X_sim[t] = A@x_t
        # update state
        x_t = X_sim[t]
    
    if plot:
        if fig is None:
            fig = go.Figure()
        draw_trace_3d(fig, X_sim, color=color, label='simulation')
        fig.show()
        if savefig:
            utils.save_and_push_figure(fig, fig_name=f'lds_sim{fig_suffix}', fig_type='plotly', local_path=savefigpath, push_to_remote=push_to_remote, remote_path=remote_path, bypass_local=bypass_local)
    return X_sim, fig

def sim_with_noise(A, Q, C, R,
    mu0 = None,
    S0 = None,
    n_obs=50,
    T=100,
    dt=0.01,
    seed=42
):
    """
    Simulates high-dimensional data from a low-dim LDS, given LDS parameters A, Q, C, R.
    Assumes guassian distribution for process noise (Q) and emissions noise (R).
    Assmues guassian distribution for initial state

    'A' : np.ndarray(latent_dim, latent_dim), # dynamics matrix
    'Q' : np.ndarray(latent_dim, latent_dim), # dynamics process guassian noise covariance matrix
    'C' : np.ndarray(emission_dim, latent_dim), # emission matrix that maps low dim latents back into high dim data
    'R' : np.ndarray(emission_dim, emission_dim), # emission gussian noise covariance matrix 

    Returns
    -------
    Y : (n_obs, T, emission_dim) data array
    X_true : (n_obs, T, latent_dim) ground-truth latent states
    """
    rng = np.random.default_rng(seed)
    # Initial state distribution - if not specified, then x0 ~ N(0, 1)
    if mu0 is None: 
        mu0 = np.zeros(latent_dim)
    if S0 is None: 
        S0 = np.eye(latent_dim)

    # --- Simulate independent observations of the system ---
    X_true = np.zeros((n_obs, T, latent_dim))
    Y      = np.zeros((n_obs, T, emission_dim))

    for obs in range(n_obs):
        x = rng.multivariate_normal(mu0, S0) # generate random inital point
        for t in range(T):
            X_true[obs, t] = x
            # Observation: firing rate = C @ x + noise (can be clipped to ≥0)
            y = C @ x + rng.multivariate_normal(np.zeros(emission_dim), R)
            Y[obs, t] = y
            # Propagate latent state
            x = A @ x + rng.multivariate_normal(np.zeros(latent_dim), Q)

    params = dict(A=A, C=C, Q=Q, R=R, mu0=mu0, S0=S0)
    return Y, X_true


# plotting routines

def plot_ll(ll):
    fig, ax = plt.subplots()
    ax.plot(ll, color='k')
    ax.set_xlabel("iteration") 
    ax.set_ylabel("log likelihood") 
    fig.suptitle("convergence")
    return fig

def plot_eigenvalues(eigval_list):
    fig, ax = plt.subplots()
    # plot eigenvalues
    real_comp = [eigval.real for eigval in eigval_list]
    im_comp = [eigval.imag for eigval in eigval_list]
    ax.scatter(real_comp, im_comp)
    # plot unit circle
    angs = np.linspace(0, 2*np.pi, 100)
    x = np.cos(angs)
    y = np.sin(angs)
    ax.plot(x,y, label='unit circle', linewidth=2)
    ax.set_title("eigenvalues of A")
    ax.set_xlabel("real component")
    ax.set_ylabel("imag component")
    # set scaling
    ax.set_xlim([np.min(real_comp)-0.2, np.max(real_comp)+0.2])
    ax.set_ylim([np.min(im_comp)-0.2, np.max(im_comp)+0.2])
    return fig, ax

def plot_sim(X_sim, A, with_vector_field=1, fig=None, savefig=0, savefigpath='.', figsuffix=''):
    latent_dim = X_sim.shape[1]
    if latent_dim == 2:
        if fig is None:
            fig, ax = plt.subplots()
        for n in range(X_sim.shape[0]):
            ax.scatter(x=X_sim[n, :, 0], y=X_sim[n, : 1])
    elif latent_dim == 3:
        if fig is none:
            fig = go.Figure()
    X_sim =



# create my own custom dataclass for this 
@dataclass
class LinearDynamicalSystem:
    '''
        Discrete Linear Dynamical System Model

        X_{t+1} = AX_{t} + Q 
        Y_{t} = CX_{t} + R
    '''
    name: str
    latent_dim: int # n latent dims
    emission_dim: int 
    A: np.typing.NDArray[np.float64] # dynamics matrix
    Q: np.typing.NDArray[np.float64] | None = None # Q; process covariance noise
    R: np.typing.NDArray[np.float64] | None = None # R; emissions covariance noise
    C: np.typing.NDArray[np.float64] | None = None # C; mapping from latent to emissions 
    Y: np.typing.NDArray[np.float64] | None = None # Y; emissions, data used to fit LDS
    X: np.typing.NDArray[np.float64] | None = None # X; latent states

    def get_eig(self, plot=0, savefig=0, savefigpath='.',  fig_suffix='', push_to_remote=0, remote_path=FIG_PATH, bypass_local=0): 
        eigval, eigvec = np.linalg.eig(self.A)
        if plot:
            fig, ax= plot_eigenvalues(eigval)
            if savefig:
                utils.save_and_push_figure(fig, fig_name=f'lds_eig_{self.name}{fig_suffix}', fig_type='matplotlib', local_path=savefigpath, push_to_remote=push_to_remote, remote_path=remote_path, bypass_local=bypass_local)
        return eigval, eigvec 

    def get_fitted_traj(self, plot=0, savefig=0, savefigpath='.',  fig_suffix='', push_to_remote=0, remote_path=FIG_PATH, bypass_local=0):
        ''' Obtain fit from 1-time step transformation of all timepoints '''
        A, X= self.A, self.X
        if X is None:
            raise AttributeError(f"Must obtain X, latent states to perform get_fit. Error message: {e}") 
        X_tp1_hat = (A@X.T).T
        X_tp1_hat = X_tp1_hat[:-1]
        X_tp1 = X[1:]
        print(X_tp1.shape, X_tp1_hat.shape)
        sse = np.linalg.norm(X_tp1_hat - X_tp1, 'fro')**2
        print(f"Sum of squared error of data and lstsq fit is {sse}")
        fig = go.Figure()
        if plot:
            # plot empirical latents and fitted latents in top 3 factors
            fig = plot_fit_3d(X_tp1, X_tp1_hat, fig=fig)
            standardize_plotly(fig, axis_labels=['factor 1', 'factor 2', 'factor 3'], title='lds fit')
            fig.show()
            if savefig:
                utils.save_and_push_figure(fig, fig_name=f'lds_fit_{self.name}{fig_suffix}', fig_type='plotly', local_path=savefigpath, push_to_remote=push_to_remote, remote_path=remote_path, bypass_local=bypass_local)
        return sse, fig

    def get_sim(self, x0, tlen, with_noise=0, s0=None, n_obs=50, fig=None, color='rgba(0, 255, 0, 1)', plot=0, savefig=0, savefigpath='.',  fig_suffix='', push_to_remote=0, remote_path=FIG_PATH, bypass_local=0):
        ''' Simulate dynamics for tlen time steps from A using an initial time point from X'''
        A, Q, C, R = self.A, self.Q, self.C, self.R
        
        if not with_noise:
            X_sim, fig= sim_wo_noise(x0, tlen, A, fig=fig, color=color, plot=plot, savefig=savefig, savefigpath=savefigpath, fig_suffix=f'_{self.name}', push_to_remote=push_to_remote, remote_path=remote_path, bypass_local=bypass_local)
        else:
            if Q is None or C is None or R is None:
                raise AttributeError("Must obtain Q, C, R to simulate with noise")
            Y_sim, X_sim = sim_with_noise(A, Q, C, R, x0, s0, T=tlen, n_obs=n_obs)

        draw_trace_3d
        return X_sim
    
    def plot_vector_field(self, xpoints=np.meshgrid(-1,1,5), ypoints=np.meshgrid(-1,1,5), zpoints=np.meshgrid(-1,1,5), scale=2, line_width=4, colorscale='Viridis', conesize=0.7, fig=None, savefig=0, savefigpath='.', fig_suffix='', push_to_remote=0, remote_path=FIG_PATH, bypass_local=0):
        A = self.A
        fig = pvf.plot_vector_field_A(A, xpoints, ypoints, zpoints)
        if savefig:
            utils.save_and_push_figure(fig, fig_name=f'lds_vectorfield_{self.name}{fig_suffix}', fig_type='plotly', local_path=savefigpath, push_to_remote=push_to_remote, remote_path=remote_path, bypass_local=bypass_local)
    
        return fig

