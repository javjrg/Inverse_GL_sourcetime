import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, csc_matrix, kron, identity
from scipy.sparse.linalg import splu
import time

# =============================================================
#   Recovery of q(x,y) in f = q(x,y) * g(x,y,t)
#   u_t = (a + i b) Δu + p u + f,  Ω=(0,Lx)×(0,Ly)
#   Spatial discretization: 5-pt Laplacian with homogeneous Dirichlet
#   Time discretization: Crank-Nicolson
#   Functional: J(u,f) = 0.5 * ||u(T) - u_meas(T)||^2 + (reg/2) * ∫_0^T ||f||^2 dt
#   Optimization in q (static in time).
# =============================================================

# ========= Parameters (2D) =========
a = 0.0036
b = 0.0015
T = 1.0
Lx = 1.0
Ly = 1.0
Nx = 100          # number of cells in x (Nx+1 nodes including boundaries)
Ny = 100          # number of cells in y
Nt = 70

dx = Lx / Nx
dy = Ly / Ny
dt = T / Nt

x = np.linspace(0, Lx, Nx + 1)
y = np.linspace(0, Ly, Ny + 1)
t = np.linspace(0, T, Nt + 1)

X, Y = np.meshgrid(x, y, indexing='xy')

# ========= Optimization parameters =========
reg   = 1e-5 #1e-2#1e-5     # L2 penalty on f (induced on q via g)
tol = 1e-5
# Projection (optional). If ||q_true|| is known, set USE_ORACLE_R=True
USE_ORACLE_R = False
max_iter = 20000
restart_every = 5
c_armijo = 1e-3
max_line_search = 30
step_ini = 2.0 #2.0

noise_level = 0.0 #0.01
IC = "IC-A"    # initial state
q_kind = "Q3"   # shape of q_true
g_kind = "Gt-const"  # known pattern g(x,y,t): see make_G_full below

# ========= Constant complex potential =========
p = 0.2 + 0.1j
# =============================================================

# ================= Generators for u0, q_true and g = G_full =================
def make_u0(kind="IC-A", seed=0):
    if kind == "IC-A":
        U = np.sin(np.pi*X) * np.sin(np.pi*Y)
    elif kind == "IC-B":
        xc, yc, s0 = 0.5, 0.5, 0.12
        U = np.exp(-((X-xc)**2 + (Y-yc)**2)/(2*s0**2))
    elif kind == "IC-C":
        U = np.sin(2*np.pi*X) * np.sin(2*np.pi*Y)
    elif kind == "IC-D":
        U = np.sin(np.pi*X)*np.sin(np.pi*Y) + np.sin(2*np.pi*X)*np.sin(np.pi*Y)
        U = U/np.sqrt(2)
    elif kind == "IC-E":
        rng = np.random.default_rng(seed)
        U = np.zeros_like(X, dtype=float)
        ks = [(kx,ky) for kx in range(1,4) for ky in range(1,4)]
        rng.shuffle(ks)
        for (kx,ky) in ks[:6]:
            phase = rng.uniform(0,2*np.pi)
            amp   = rng.uniform(0.3,1.0)/(kx+ky)
            U += amp*np.sin(kx*np.pi*X + phase)*np.sin(ky*np.pi*Y - phase)
        U = U/np.max(np.abs(U))
    else:
        raise ValueError("unrecognized u0 kind.")
    # Homogeneous Dirichlet at t=0
    U[0, :] = 0.0; U[-1, :] = 0.0; U[:, 0] = 0.0; U[:, -1] = 0.0
    return U

def make_q_true_full(kind="Q1"):
    """
    Returns q_true on the full mesh (Ny+1 x Nx+1), allowing patterns
    real and complex. Sets q=0 on the boundary for consistency with f=q*G.
    
    Kinds (reales, como antes):
      - "Q1": centered gaussian
      - "Q2": mixed sinusoidal combination
      - "Q3": high frequency sinusoidal

    Kinds (complejos, añadidos):
      - "Q1c": Q1 with global phase e^{i theta}
      - "Q2c-plane": Q2 with plane phase e^{i(px x + py y)}
      - "Q3c-mix": mix Re(Q3) + i * (different sinusoidal mode)
      - "Qrandc": random combination of sines/cosines with complex coefficients
    """
    theta = np.pi/3     # global phase for Q1c
    px, py = 2*np.pi, 1.5*np.pi  # plane phase for Q2c-plane
    rng = np.random.default_rng(1)

    # --- Real (compatible with your version) ---
    if kind == "Q1":
        sig = 0.12
        qf = np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sig**2)).astype(complex)

    elif kind == "Q2":
        qf = (np.sin(2*np.pi*X)*np.sin(np.pi*Y)
              + 0.7*np.sin(3*np.pi*X)*np.sin(2*np.pi*Y)).astype(complex)

    elif kind == "Q3":
        qf = (np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)).astype(complex)

    # --- Complex (new) ---
    elif kind == "Q0c":
        sig = 0.12
        env = np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sig**2))
        qf = 1j * env * np.sin(np.pi*X) * np.sin(np.pi*Y)
    elif kind == "Q1c":
        sig = 0.12
        base = np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sig**2))
        qf = base * np.exp(1j*theta)

    elif kind == "Q2c-plane":
        base = (np.sin(2*np.pi*X)*np.sin(np.pi*Y)
                + 0.7*np.sin(3*np.pi*X)*np.sin(2*np.pi*Y))
        phase = np.exp(1j*(px*X + py*Y))
        qf = base * phase

    elif kind == "Q3c-mix":
        base_re = np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)
        base_im = 0.7*np.sin(3*np.pi*X)*np.sin(2*np.pi*Y)
        qf = base_re + 1j*base_im

    elif kind == "Qrandc":
        qf = np.zeros_like(X, dtype=complex)
        bands = [(1,1),(1,2),(2,1),(2,2),(3,1),(1,3)]
        rng.shuffle(bands)
        for (kx,ky) in bands[:6]:
            a = rng.uniform(0.4,1.0) * np.exp(1j*rng.uniform(0,2*np.pi))
            qf += a * np.sin(kx*np.pi*X) * np.sin(ky*np.pi*Y)
        # optional normalization
        qf = qf / (np.max(np.abs(qf)) + 1e-15)

    else:
        raise ValueError("unrecognized q_true kind.")

    # Zero boundary (optional but consistent with f in interior)
    qf[0,:]=0; qf[-1,:]=0; qf[:,0]=0; qf[:,-1]=0
    return qf


def make_G_full(kind="Gt-const"):
    """
    Creates G_full[n,y,x] = g(x,y,t_n) para n=0..Nt-1 (se usa f^n en CN).
    Returns shape (Nt, Ny+1, Nx+1), dtype=complex.

    Real kinds (as before):
      - "Gt-const": g(t)=1
      - "Gt-sinT":  g(t)=sin(2π t/T)
      - "Gxy-sinX-sinY": spatial only, constant in t
      - "GxyT-gaussXY-cosT": spatial gaussian * temporal cos

    Complex kinds (added):
      - "Gt-exp-iwt":           g(t)=exp(i ω t)      (ω=4π/T)
      - "Gt-two-tone":          c1 e^{i ω1 t}+c2 e^{i ω2 t}
      - "Gt-chirp":             exp(i (ω0 t + ½ α t^2))
      - "GxyT-gaussXY-exp-iwt": spatial gaussian * exp(i ω t)
      - "Gxy-complex-plane":    exp(i (kx x + ky y)) (spatial only)
      - "GxyT-vortex":          e^{i m θ(x,y)} * spatial envelope * exp(i ω t)
    """
    G_full = np.zeros((Nt, Ny+1, Nx+1), dtype=complex)

    # parámetros de ejemplo (puedes ajustarlos)
    w  = 4*np.pi / T
    w1 = 2*np.pi / T
    w2 = 6*np.pi / T
    c1, c2 = 1.0, 0.6
    w0 = 2*np.pi / T
    alpha = 8*np.pi / (T**2)
    kx, ky = 2*np.pi, 1.5*np.pi
    m_vortex = 1           # vortex topological charge
    xc, yc = 0.5, 0.5
    sig_xy = 0.10

    if kind == "Gt-const":
        for n in range(Nt):
            G_full[n,:,:] = 1.0

    elif kind == "Gt-sinT":
        gt = np.sin(2*np.pi*t[:-1]/T)
        for n in range(Nt):
            G_full[n,:,:] = gt[n]
    
    elif kind == "Gt-cosT":
        gt = np.cos(2*np.pi*t[:-1]/T)  # gt(T)=1
        for n in range(Nt):
            G_full[n,:,:] = gt[n]

    elif kind == "Gxy-sinX-sinY":
        Gxy = np.sin(np.pi*X)*np.sin(np.pi*Y)
        for n in range(Nt):
            G_full[n,:,:] = Gxy

    elif kind == "GxyT-gaussXY-cosT":
        Gxy = np.exp(-((X-0.6)**2 + (Y-0.4)**2)/(2*sig_xy**2))
        gt  = np.cos(2*np.pi*t[:-1]/T)
        for n in range(Nt):
            G_full[n,:,:] = Gxy * gt[n]

    # --------- Complejos nuevos ----------
    elif kind == "Gt-exp-iwt":
        for n, tn in enumerate(t[:-1]):
            G_full[n,:,:] = np.exp(1j*w*tn)

    elif kind == "Gt-two-tone":
        for n, tn in enumerate(t[:-1]):
            G_full[n,:,:] = c1*np.exp(1j*w1*tn) + c2*np.exp(1j*w2*tn)

    elif kind == "Gt-chirp":
        for n, tn in enumerate(t[:-1]):
            phase = w0*tn + 0.5*alpha*(tn**2)
            G_full[n,:,:] = np.exp(1j*phase)

    elif kind == "GxyT-gaussXY-exp-iwt":
        Gxy = np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sig_xy**2))
        for n, tn in enumerate(t[:-1]):
            G_full[n,:,:] = Gxy * np.exp(1j*w*tn)

    elif kind == "Gxy-complex-plane":
        phase_xy = np.exp(1j*(kx*X + ky*Y))
        for n in range(Nt):
            G_full[n,:,:] = phase_xy

    elif kind == "GxyT-vortex":
        theta = np.arctan2(Y - yc, X - xc)     # polar angle
        envelope = np.exp(-((X-xc)**2 + (Y-yc)**2)/(2*sig_xy**2))
        phase_xy = np.exp(1j*m_vortex*theta)
        for n, tn in enumerate(t[:-1]):
            G_full[n,:,:] = envelope * phase_xy * np.exp(1j*w*tn)

    else:
        raise ValueError("unrecognized g kind.")

    # Zero boundary (consistent with Dirichlet in u and f=q*G)
    G_full[:, 0, :] = 0.0; G_full[:, -1, :] = 0.0; G_full[:, :, 0] = 0.0; G_full[:, :, -1] = 0.0
    return G_full

def interior_from_full(f_full):
    return f_full[:-1, 1:-1, 1:-1]  # note: for t-dependent fields with Nt+1
def interior2d_from_full(Q_full):
    return Q_full[1:-1, 1:-1]       # for 2D objects Ny+1 x Nx+1

# --- Choose IC, q_true and known g ---
u0 = make_u0(IC)
q_true_full = make_q_true_full(q_kind)
q_true = interior2d_from_full(q_true_full)  # (Ny-1, Nx-1)

G_full = make_G_full(g_kind)
G = G_full[:, 1:-1, 1:-1]                  # (Nt, Ny-1, Nx-1)

# ========= Operators (Homogeneous Dirichlet) =========
t0_setup = time.time()
main_x = -2.0 * np.ones(Nx - 1)
off_x = np.ones(Nx - 2)
Lx_1d = diags([off_x, main_x, off_x], [-1, 0, 1], format='csc') / dx**2

main_y = -2.0 * np.ones(Ny - 1)
off_y = np.ones(Ny - 2)
Ly_1d = diags([off_y, main_y, off_y], [-1, 0, 1], format='csc') / dy**2

Ix = identity(Nx - 1, format='csc')
Iy = identity(Ny - 1, format='csc')

Lapl_2d = kron(Iy, Lx_1d, format='csc') + kron(Ly_1d, Ix, format='csc')
I2 = identity((Nx - 1) * (Ny - 1), format='csc')

P = p * I2
A = (a + 1j * b) * Lapl_2d + P
A_adj = A.conj().T

M_left  = csc_matrix(I2 - 0.5 * dt * A)
M_right = csc_matrix(I2 + 0.5 * dt * A)
M_left_adj  = csc_matrix(I2 - 0.5 * dt * A_adj)
M_right_adj = csc_matrix(I2 + 0.5 * dt * A_adj)

LU_left     = splu(M_left)
LU_left_adj = splu(M_left_adj)

# ========= Reshaping helpers =========
def vec(U_int):
    return U_int.reshape(-1)

def unvec(u_vec):
    return u_vec.reshape((Ny - 1, Nx - 1))

# ========= Forward and adjoint solvers =========
def forward_solve(f):
    """
    Crank-Nicolson 2D (interior nodes):
      (I - dt/2 A) u^{n+1} = (I + dt/2 A) u^n + dt f^n.
    Input: f ∈ C^{Nt × (Ny-1) × (Nx-1)} (interior; tiempos 0..Nt-1).
    Returns: u ∈ C^{(Nt+1) × (Ny+1) × (Nx+1)} con bordes 0 y u^0 = u0 (en interior).
    """
    assert f.shape == (Nt, Ny - 1, Nx - 1)
    u = np.zeros((Nt + 1, Ny + 1, Nx + 1), dtype=complex)

    # initial condition
    u[0, :, :] = 0.0
    u[0, 1:-1, 1:-1] = u0[1:-1, 1:-1]

    u_vec = vec(u[0, 1:-1, 1:-1])
    for n in range(Nt):
        rhs = M_right @ u_vec + dt * vec(f[n])
        u_vec = LU_left.solve(rhs)
        u[n + 1, 1:-1, 1:-1] = unvec(u_vec)
    return u

def adjoint_solve(u, u_meas, time_tracking=False):
    """
    Discrete adjoint for terminal cost.
    z^N = u^N - u_meas^N,
    (I - dt/2 A^*) z^n = (I + dt/2 A^*) z^{n+1} + [time_tracking] dt*(u^n-u_meas^n).
    """
    z = np.zeros_like(u, dtype=complex)
    z[-1, 1:-1, 1:-1] = u[-1, 1:-1, 1:-1] - u_meas[-1, 1:-1, 1:-1]
    z_vec = vec(z[-1, 1:-1, 1:-1])
    for n in reversed(range(Nt)):
        rhs = M_right_adj @ z_vec
        if time_tracking:
            rhs = rhs + dt * vec(u[n, 1:-1, 1:-1] - u_meas[n, 1:-1, 1:-1])
        z_vec = LU_left_adj.solve(rhs)
        z[n, 1:-1, 1:-1] = unvec(z_vec)
    return z

#def add_noise(u_meas, noise_level=0.01, seed=None):
#    rng = np.random.default_rng(seed)
#    noise = rng.standard_normal(u_meas.shape) + 1j * rng.standard_normal(u_meas.shape)
#    norm_u = np.    sqrt(np.sum(np.abs(u_meas)**2))
#    norm_noise = np.sqrt(np.sum(np.abs(noise)**2))
#    noise = noise / norm_noise * noise_level * norm_u
#    return u_meas + noise


def add_noise(u_meas, noise_level=0.01, seed=None):
    """
    Adds complex noise to the final slice N, only in the interior,
    with relative norm 'noise_level' wrt ||u_meas^N||_{L^2(\Omega)}.
    Maintains homogeneous Dirichlet on the boundary.
    """
    rng = np.random.default_rng(seed)
    u_noisy = u_meas.copy()

    U = u_noisy[-1, 1:-1, 1:-1]
    noise = rng.standard_normal(U.shape) + 1j * rng.standard_normal(U.shape)

    norm_U = np.sqrt(np.sum(np.abs(U)**2))
    norm_noise = np.sqrt(np.sum(np.abs(noise)**2)) + 1e-30
    noise = noise / norm_noise * noise_level * norm_U

    u_noisy[-1, 1:-1, 1:-1] = U + noise

    # Re-imposes Dirichlet
    u_noisy[-1, 0, :] = 0.0; u_noisy[-1, -1, :] = 0.0
    u_noisy[-1, :, 0] = 0.0; u_noisy[-1, :, -1] = 0.0
    return u_noisy


# ========= Cost, inner products and auxiliary operators =========
def compute_cost(u, f, u_meas):
    uT = u[-1, 1:-1, 1:-1]
    mT = u_meas[-1, 1:-1, 1:-1]
    misfit = 0.5 * np.sum(np.abs(uT - mT) ** 2) * dx * dy
    reg_term = 0.5 * reg * np.sum(np.abs(f) ** 2) * dx * dy * dt
    return misfit + reg_term

def inner_st(A_, B_):
    # Real inner product in space-time
    return np.sum(np.real(A_ * np.conj(B_))) * dx * dy * dt

def inner_sp(A_, B_):
    # Real inner product only in space (for q)
    return np.sum(np.real(A_ * np.conj(B_))) * dx * dy

def lap2d_on_field(F):  # F: (Nt, Ny-1, Nx-1)
    assert F.shape == (Nt, Ny-1, Nx-1)
    out = np.empty_like(F)
    for n in range(Nt):
        out[n] = unvec(Lapl_2d @ vec(F[n]))
    return out



def lap2d_static(Q):  # para H1 en q
    return unvec(Lapl_2d @ vec(Q))

# ========== Construction of f from q and G ==========
def build_f_from_q(q, G):
    # f[n] = q ⊙ G[n]
    return G * q[None, :, :]

# ========= Gradients =========
def grad_f_from_adjoint(z, f):
    """
    Gradient of J wrt f (identical to your original version),
    including reg_s/reg_t in f if active.
    """
    #g = dt * z[1:, 1:-1, 1:-1] + reg * f
    return z[1:, 1:-1, 1:-1] + reg * f
    #return g

def grad_q_from_adjoint(z, q, G):
    """
    Chain rule: ∇_q J = sum_n conj(G_n) * ∇_f J_n  +  reg_directa_en_q
    """
    #f = build_f_from_q(q, G)
    #g_f = grad_f_from_adjoint(z, f)
    #grad_q = np.sum(np.conj(G) * g_f, axis=0)  # (Ny-1, Nx-1)
    #return grad_q
    Z = z[1:, 1:-1, 1:-1]             # z^{n+1} en interior
    S = dt * np.sum(np.conj(G) * Z, axis=0)            # Δt Σ conj(G) z
    G2dt = dt * np.sum(np.abs(G)**2, axis=0)           # Δt Σ |G|^2
    return  S + reg * G2dt * q

# ===================== METRICS (helpers) =====================
def l2_spacetime(F):
    return np.sqrt(np.sum(np.abs(F)**2) * dx * dy * dt)

def l2_space(Q):
    return np.sqrt(np.sum(np.abs(Q)**2) * dx * dy)

def relerr_q(q_rec, q_true):
    num = l2_space(q_rec - q_true)
    den = l2_space(q_true) + 1e-30
    return np.real(num / den)

def relerr_uT(u_rec, u_meas):
    uT = u_rec[-1, 1:-1, 1:-1]
    mT = u_meas[-1, 1:-1, 1:-1]
    num = np.sqrt(np.sum(np.abs(uT - mT)**2) * dx * dy)
    den = np.sqrt(np.sum(np.abs(mT)**2) * dx * dy) + 1e-30
    return np.real(num / den)

# ====== Initialize histories ======
J_hist = []
Grad_hist = []
RelErr_q_hist = []
RelErr_uT_hist = []
Step_hist = []

t1_setup = time.time()
time_setup = t1_setup - t0_setup

# ========= Initialization =========
q = np.zeros((Ny - 1, Nx - 1), dtype=complex)   # variable to optimize
f_true = build_f_from_q(q_true, G)

# --- Generate measurements ---
t0_data = time.time()
u_meas = forward_solve(f_true)
u_meas = add_noise(u_meas, noise_level=noise_level, seed=42)
t1_data = time.time()
time_data = t1_data - t0_data

# initial state and adjoint
t0_init_state = time.time()
f = build_f_from_q(q, G)
u = forward_solve(f)
z = adjoint_solve(u, u_meas, time_tracking=False)

# Spatial projection radius for q (optional)
if USE_ORACLE_R:
    r_q = 1.05 * l2_space(q_true)
else:
    r_q = np.inf

def project_spatial(q, R):
    if not np.isfinite(R):
        return q
    nrm = l2_space(q)
    return (R / nrm) * q if nrm > R else q

# ========= NCG loop for q =========
grad = grad_q_from_adjoint(z, q, G)
d = -grad
t1_init_state = time.time()
time_init_state = t1_init_state - t0_init_state

cost_hist = []
grad_norms = []

t0_opt = time.time()

for k in range(1, max_iter + 1):
    f = build_f_from_q(q, G)
    u = forward_solve(f)
    cost_old = compute_cost(u, f, u_meas)
    cost_hist.append(cost_old)

    gdotd = inner_sp(grad, d)
    if (gdotd >= 0) or (k % restart_every == 0):
        d = -grad
        gdotd = inner_sp(grad, d)

    # Line search (Armijo)
    step = step_ini
    accepted = False
    for _ in range(max_line_search):
        q_try = project_spatial(q + step * d, r_q)
        f_try = build_f_from_q(q_try, G)
        u_try = forward_solve(f_try)
        cost_try = compute_cost(u_try, f_try, u_meas)
        if cost_try <= cost_old + c_armijo * step * gdotd:
            accepted = True
            break
        step *= 0.5

    if not accepted:
        step = 1e-2
        q_try = project_spatial(q + step * d, r_q)
        f_try = build_f_from_q(q_try, G)
        u_try = forward_solve(f_try)
        cost_try = compute_cost(u_try, f_try, u_meas)

    # Update
    q = q_try
    u = u_try
    z = adjoint_solve(u, u_meas, time_tracking=False)
    grad_new = grad_q_from_adjoint(z, q, G)
    

    # Diagnostics
    gnorm = np.sqrt(inner_sp(grad_new, grad_new))
    grad_norms.append(gnorm)

    # ---- Logging ----
    J_hist.append(cost_try)
    Grad_hist.append(gnorm)
    RelErr_q_hist.append(relerr_q(q, q_true))
    RelErr_uT_hist.append(relerr_uT(u, u_meas))
    Step_hist.append(step)

    # Polak-Ribiere with safeguard
    yk = grad_new - grad
    num = inner_sp(yk, grad_new)
    den = inner_sp(grad, grad) + 1e-15
    beta = max(0.0, num / den)
    d = -grad_new + beta * d
    grad = grad_new

    print(f"Iter {k:4d}: J = {cost_try:.6e}, ||grad_q|| = {gnorm:.3e}, step = {step:.2e}, beta = {beta:.3e}")

    if gnorm < tol:
        print(f"Stopping due to ||grad_q|| < tol at iter {k}")
        break

t1_opt = time.time()
time_opt = t1_opt - t0_opt

# ========= Final solution =========
q_rec = q.copy()
f_rec = build_f_from_q(q_rec, G)
u_final = forward_solve(f_rec)

# ===================== FIGURES =====================
def common_limits(A, B):
    m = np.nanmax(np.abs([np.real(A).max(), np.real(A).min(),
                          np.real(B).max(), np.real(B).min()]))
    return (-m if np.isfinite(m) and m>0 else -1.0, m if np.isfinite(m) and m>0 else 1.0)


def fig_uT_comparison_separate(u_rec, u_meas, cmap='jet'):
    U = np.real(u_rec[-1])
    M = np.real(u_meas[-1])

    # Same scale for U and M
    vmin, vmax = common_limits(U, M)

    # 1) Re(u(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(U, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ReU_rec.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 2) Re(u_meas(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(M, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u_meas(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ReU_meas.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 3) Re(u(T) - u_meas(T)) con symmetric scale
    D = U - M
    m = np.nanmax(np.abs(D))
    vmin3, vmax3 = (-m, m)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(D, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin3, vmax=vmax3, cmap=cmap)
    #plt.title('Re(u(T) - u_meas(T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ReU_diff.pdf", dpi=300, bbox_inches='tight')
    plt.show()


def fig_uT_comparison_separate_im(u_rec, u_meas, cmap='jet'):
    Uim = np.imag(u_rec[-1])
    Mim = np.imag(u_meas[-1])

    # Same scale for U and M
    vmin, vmax = common_limits(Uim, Mim)

    # 1) Im(u(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Uim, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ImU_rec.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 2) Im(u_meas(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Mim, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u_meas(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ImU_meas.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 3) Im(u(T) - u_meas(T)) con symmetric scale
    Dim = Uim - Mim
    m = np.nanmax(np.abs(Dim))
    vmin3, vmax3 = (-m, m)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(Dim, extent=[0, Lx, 0, Ly], origin='lower',
                    vmin=vmin3, vmax=vmax3, cmap=cmap)
    #plt.title('Im(u(T) - u_meas(T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/ImU_diff.pdf", dpi=300, bbox_inches='tight')
    plt.show()

def fig_qT_comparison_separate(q_rec, q_true, cmap='jet'):
    F = np.real(q_rec)
    Gg = np.real(q_true)

    # Same scale for U and M
    vmin, vmax = common_limits(F, Gg)

    # 1) Re(u(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(F, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Req_rec.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 2) Re(u_meas(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Gg, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u_meas(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Req_true.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 3) Re(u(T) - u_meas(T)) con symmetric scale
    H = F - Gg
    m = np.nanmax(np.abs(H))
    vmin3, vmax3 = (-m, m)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(H, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin3, vmax=vmax3, cmap=cmap)
    #plt.title('Re(u(T) - u_meas(T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Req_diff.pdf", dpi=300, bbox_inches='tight')
    plt.show()

def fig_qT_comparison_separate_im(q_rec, q_true, cmap='jet'):
    Fim = np.imag(q_rec)
    Ggim = np.imag(q_true)

    # Same scale for U and M
    vmin, vmax = common_limits(Fim, Ggim)

    # 1) Re(u(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Fim, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Imq_rec.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 2) Re(u_meas(x,y,T))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Ggim, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin, vmax=vmax, cmap=cmap)
    #plt.title('Re(u_meas(x,y,T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Imq_true.pdf", dpi=300, bbox_inches='tight')
    plt.show()

    # 3) Re(u(T) - u_meas(T)) con symmetric scale
    Him = Fim - Ggim
    m = np.nanmax(np.abs(Him))
    vmin3, vmax3 = (-m, m)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(Him, extent=[dx, Lx-dx, dy, Ly-dy], origin='lower',
                    vmin=vmin3, vmax=vmax3, cmap=cmap)
    #plt.title('Re(u(T) - u_meas(T))')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("figs/Imq_diff.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    



print("\n=== FINAL SUMMARY (metrics) ===")
print(f"RelErr_q final = {relerr_q(q_rec, q_true):.4e}")
print(f"RelErr_uT final = {relerr_uT(u_final, u_meas):.4e}")

print("\n=== CPU TIME TABLE ===")
print(f"{'Component':<35} | {'Time (s)':<10}")
print("-" * 50)
print(f"{'Setup (Matrices & LU Fact.)':<35} | {time_setup:>10.4f}")
print(f"{'Synthetic Data Generation':<35} | {time_data:>10.4f}")
print(f"{'Initial State and Adjoint':<35} | {time_init_state:>10.4f}")
print(f"{'NCG Optimization Loop':<35} | {time_opt:>10.4f}")
print("-" * 50)
print(f"{'Total Time (without figures)':<35} | {time_setup + time_data + time_init_state + time_opt:>10.4f}")
print("===============================\n")

fig_uT_comparison_separate(u_final, u_meas)
fig_uT_comparison_separate_im(u_final, u_meas)
fig_qT_comparison_separate(q_rec, q_true)
fig_qT_comparison_separate_im(q_rec, q_true)

