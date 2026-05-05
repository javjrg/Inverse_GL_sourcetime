import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, csc_matrix, kron, identity
from scipy.sparse.linalg import splu
import time
import os

# =============================================================
#   Recovery of q(x,y,z) in f = q(x,y,z) * g(x,y,z,t)
#   u_t = (a + i b) Δu + p u + f,  Ω=(0,Lx)×(0,Ly)×(0,Lz)
#   Spatial discretization: 7-pt 3D Laplacian with homogeneous Dirichlet
#   Time discretization: Crank-Nicolson
#   Functional: J(u,f) = 0.5 * ||u(T) - u_meas(T)||^2 + (reg/2) * ∫_0^T ||f||^2 dt
# =============================================================

# ========= Parameters (3D) =========
a = 0.0036
b = 0.0015
T = 1.0
Lx = 1.0
Ly = 1.0
Lz = 1.0

Nx = 25          
Ny = 25         
Nz = 25          
Nt = 70

dx = Lx / Nx
dy = Ly / Ny
dz = Lz / Nz
dt = T / Nt

x = np.linspace(0, Lx, Nx + 1)
y = np.linspace(0, Ly, Ny + 1)
z = np.linspace(0, Lz, Nz + 1)
t = np.linspace(0, T, Nt + 1)

Z, Y, X = np.meshgrid(z, y, x, indexing='ij')

# ========= Optimization parameters =========
reg   = 1e-5     
tol = 1e-5
USE_ORACLE_R = False
max_iter = 20000
restart_every = 5
c_armijo = 1e-3
max_line_search = 30
step_ini = 2.0 

noise_level = 0.0 
IC = "IC-A"    
q_kind = "Q2" 
g_kind = "Gt-const"  

# ========= Constant complex potential =========
p = 0.2 + 0.1j

# ================= Generators =================
def make_u0(kind="IC-A", seed=0):
    if kind == "IC-A":
        U = np.sin(np.pi*X) * np.sin(np.pi*Y) * np.sin(np.pi*Z)
    elif kind == "IC-B":
        xc, yc, zc, s0 = 0.5, 0.5, 0.5, 0.12
        U = np.exp(-((X-xc)**2 + (Y-yc)**2 + (Z-zc)**2)/(2*s0**2))
    elif kind == "IC-C":
        U = np.sin(2*np.pi*X) * np.sin(2*np.pi*Y) * np.sin(2*np.pi*Z)
    else:
        U = np.sin(np.pi*X) * np.sin(np.pi*Y) * np.sin(np.pi*Z)
    
    U[0, :, :] = 0.0; U[-1, :, :] = 0.0
    U[:, 0, :] = 0.0; U[:, -1, :] = 0.0
    U[:, :, 0] = 0.0; U[:, :, -1] = 0.0
    return U

def make_q_true_full(kind="Q3"):
    if kind == "Q1":
        sig = 0.12
        qf = np.exp(-((X-0.5)**2 + (Y-0.5)**2 + (Z-0.5)**2)/(2*sig**2)).astype(complex)
    elif kind == "Q2":
        qf = (np.sin(2*np.pi*X)*np.sin(np.pi*Y)*np.sin(np.pi*Z)
              + 0.7*np.sin(3*np.pi*X)*np.sin(2*np.pi*Y)*np.sin(2*np.pi*Z)).astype(complex)
    elif kind == "Q3":
        qf = (np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)*np.sin(2*np.pi*Z)).astype(complex)
    else:
        qf = (np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)*np.sin(2*np.pi*Z)).astype(complex)

    qf[0,:,:]=0; qf[-1,:,:]=0
    qf[:,0,:]=0; qf[:,-1,:]=0
    qf[:,:,0]=0; qf[:,:,-1]=0
    return qf

def make_G_full(kind="Gt-const"):
    G_full = np.zeros((Nt, Nz+1, Ny+1, Nx+1), dtype=complex)
    if kind == "Gt-const":
        for n in range(Nt):
            G_full[n,:,:,:] = 1.0
    elif kind == "Gt-sinT":
        gt = np.sin(2*np.pi*t[:-1]/T)
        for n in range(Nt):
            G_full[n,:,:,:] = gt[n]
    else:
        for n in range(Nt):
            G_full[n,:,:,:] = 1.0

    G_full[:, 0, :, :] = 0.0; G_full[:, -1, :, :] = 0.0
    G_full[:, :, 0, :] = 0.0; G_full[:, :, -1, :] = 0.0
    G_full[:, :, :, 0] = 0.0; G_full[:, :, :, -1] = 0.0
    return G_full

def interior_from_full(f_full):
    return f_full[:-1, 1:-1, 1:-1, 1:-1]
def interior3d_from_full(Q_full):
    return Q_full[1:-1, 1:-1, 1:-1]

u0 = make_u0(IC)
q_true_full = make_q_true_full(q_kind)
q_true = interior3d_from_full(q_true_full)

G_full = make_G_full(g_kind)
G = G_full[:, 1:-1, 1:-1, 1:-1]

# ========= Operators (Homogeneous Dirichlet) =========
t0_setup = time.time()

main_x = -2.0 * np.ones(Nx - 1)
off_x = np.ones(Nx - 2)
Lx_1d = diags([off_x, main_x, off_x], [-1, 0, 1], format='csc') / dx**2

main_y = -2.0 * np.ones(Ny - 1)
off_y = np.ones(Ny - 2)
Ly_1d = diags([off_y, main_y, off_y], [-1, 0, 1], format='csc') / dy**2

main_z = -2.0 * np.ones(Nz - 1)
off_z = np.ones(Nz - 2)
Lz_1d = diags([off_z, main_z, off_z], [-1, 0, 1], format='csc') / dz**2

Ix = identity(Nx - 1, format='csc')
Iy = identity(Ny - 1, format='csc')
Iz = identity(Nz - 1, format='csc')

Lapl_3d = kron(Iz, kron(Iy, Lx_1d, format='csc'), format='csc') + \
          kron(Iz, kron(Ly_1d, Ix, format='csc'), format='csc') + \
          kron(Lz_1d, kron(Iy, Ix, format='csc'), format='csc')

I3 = identity((Nx - 1) * (Ny - 1) * (Nz - 1), format='csc')

P = p * I3
A = (a + 1j * b) * Lapl_3d + P
A_adj = A.conj().T

M_left  = csc_matrix(I3 - 0.5 * dt * A)
M_right = csc_matrix(I3 + 0.5 * dt * A)
M_left_adj  = csc_matrix(I3 - 0.5 * dt * A_adj)
M_right_adj = csc_matrix(I3 + 0.5 * dt * A_adj)

LU_left     = splu(M_left)
LU_left_adj = splu(M_left_adj)

# ========= Reshaping helpers =========
def vec(U_int):
    return U_int.reshape(-1)

def unvec(u_vec):
    return u_vec.reshape((Nz - 1, Ny - 1, Nx - 1))

# ========= Forward and adjoint solvers =========
def forward_solve(f):
    assert f.shape == (Nt, Nz - 1, Ny - 1, Nx - 1)
    u = np.zeros((Nt + 1, Nz + 1, Ny + 1, Nx + 1), dtype=complex)

    u[0, :, :, :] = 0.0
    u[0, 1:-1, 1:-1, 1:-1] = u0[1:-1, 1:-1, 1:-1]

    u_vec = vec(u[0, 1:-1, 1:-1, 1:-1])
    for n in range(Nt):
        rhs = M_right @ u_vec + dt * vec(f[n])
        u_vec = LU_left.solve(rhs)
        u[n + 1, 1:-1, 1:-1, 1:-1] = unvec(u_vec)
    return u

def adjoint_solve(u, u_meas, time_tracking=False):
    z_adj = np.zeros_like(u, dtype=complex)
    z_adj[-1, 1:-1, 1:-1, 1:-1] = u[-1, 1:-1, 1:-1, 1:-1] - u_meas[-1, 1:-1, 1:-1, 1:-1]
    z_vec = vec(z_adj[-1, 1:-1, 1:-1, 1:-1])
    for n in reversed(range(Nt)):
        rhs = M_right_adj @ z_vec
        if time_tracking:
            rhs = rhs + dt * vec(u[n, 1:-1, 1:-1, 1:-1] - u_meas[n, 1:-1, 1:-1, 1:-1])
        z_vec = LU_left_adj.solve(rhs)
        z_adj[n, 1:-1, 1:-1, 1:-1] = unvec(z_vec)
    return z_adj

def add_noise(u_meas, noise_level=0.01, seed=None):
    rng = np.random.default_rng(seed)
    u_noisy = u_meas.copy()

    U = u_noisy[-1, 1:-1, 1:-1, 1:-1]
    noise = rng.standard_normal(U.shape) + 1j * rng.standard_normal(U.shape)

    norm_U = np.sqrt(np.sum(np.abs(U)**2))
    norm_noise = np.sqrt(np.sum(np.abs(noise)**2)) + 1e-30
    noise = noise / norm_noise * noise_level * norm_U

    u_noisy[-1, 1:-1, 1:-1, 1:-1] = U + noise

    u_noisy[-1, 0, :, :] = 0.0; u_noisy[-1, -1, :, :] = 0.0
    u_noisy[-1, :, 0, :] = 0.0; u_noisy[-1, :, -1, :] = 0.0
    u_noisy[-1, :, :, 0] = 0.0; u_noisy[-1, :, :, -1] = 0.0
    return u_noisy

# ========= Cost, inner products and auxiliary operators =========
def compute_cost(u, f, u_meas):
    uT = u[-1, 1:-1, 1:-1, 1:-1]
    mT = u_meas[-1, 1:-1, 1:-1, 1:-1]
    misfit = 0.5 * np.sum(np.abs(uT - mT) ** 2) * dx * dy * dz
    reg_term = 0.5 * reg * np.sum(np.abs(f) ** 2) * dx * dy * dz * dt
    return misfit + reg_term

def inner_st(A_, B_):
    return np.sum(np.real(A_ * np.conj(B_))) * dx * dy * dz * dt

def inner_sp(A_, B_):
    return np.sum(np.real(A_ * np.conj(B_))) * dx * dy * dz

def build_f_from_q(q, G):
    return G * q[None, :, :, :]

def grad_f_from_adjoint(z_adj, f):
    return z_adj[1:, 1:-1, 1:-1, 1:-1] + reg * f

def grad_q_from_adjoint(z_adj, q, G):
    Z_int = z_adj[1:, 1:-1, 1:-1, 1:-1]
    S = dt * np.sum(np.conj(G) * Z_int, axis=0)            
    G2dt = dt * np.sum(np.abs(G)**2, axis=0)           
    return  S + reg * G2dt * q

# ===================== METRICS (helpers) =====================
def l2_spacetime(F):
    return np.sqrt(np.sum(np.abs(F)**2) * dx * dy * dz * dt)

def l2_space(Q):
    return np.sqrt(np.sum(np.abs(Q)**2) * dx * dy * dz)

def relerr_q(q_rec, q_true):
    num = l2_space(q_rec - q_true)
    den = l2_space(q_true) + 1e-30
    return np.real(num / den)

def relerr_uT(u_rec, u_meas):
    uT = u_rec[-1, 1:-1, 1:-1, 1:-1]
    mT = u_meas[-1, 1:-1, 1:-1, 1:-1]
    num = np.sqrt(np.sum(np.abs(uT - mT)**2) * dx * dy * dz)
    den = np.sqrt(np.sum(np.abs(mT)**2) * dx * dy * dz) + 1e-30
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
q = np.zeros((Nz - 1, Ny - 1, Nx - 1), dtype=complex)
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
z_adj = adjoint_solve(u, u_meas, time_tracking=False)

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
grad = grad_q_from_adjoint(z_adj, q, G)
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

    q = q_try
    u = u_try
    z_adj = adjoint_solve(u, u_meas, time_tracking=False)
    grad_new = grad_q_from_adjoint(z_adj, q, G)
    
    gnorm = np.sqrt(inner_sp(grad_new, grad_new))
    grad_norms.append(gnorm)

    J_hist.append(cost_try)
    Grad_hist.append(gnorm)
    RelErr_q_hist.append(relerr_q(q, q_true))
    RelErr_uT_hist.append(relerr_uT(u, u_meas))
    Step_hist.append(step)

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

# ===================== SUMMARY =====================
print("\n=== FINAL SUMMARY (metrics) ===")
print(f"Final RelErr_q = {relerr_q(q_rec, q_true):.4e}")
print(f"Final RelErr_uT = {relerr_uT(u_final, u_meas):.4e}")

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

# ====================================================================
#   FIGURES: 3D VOLUMETRIC PLOTS (Re & Im) + VTK EXPORT
# ====================================================================
os.makedirs("figs", exist_ok=True)

def plot_3d_scatter(arr_3d, title, filename, part='real'):
    """
    Creates a 3D scatter plot.
    
    Parameters
    ----------
    arr_3d : ndarray (complex)
        3D field to plot.
    title : str
        Plot title.
    filename : str
        Output PDF path.
    part : str
        'real' for Re(arr_3d), 'imag' for Im(arr_3d).
    """
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    if part == 'imag':
        vals = np.imag(arr_3d)
    else:
        vals = np.real(arr_3d)
    
    vmax = np.max(np.abs(vals))
    if vmax == 0:
        vmax = 1.0
    
    alphas = np.abs(vals) / vmax
    mask = alphas > 0.15
    
    if np.sum(mask) == 0:
        # If no points are above the threshold, plot all with low opacity
        p = ax.scatter(X.ravel(), Y.ravel(), Z.ravel(),
                       c=vals.ravel(), cmap='jet', alpha=0.3,
                       vmin=-vmax, vmax=vmax, marker='o', s=10)
    else:
        p = ax.scatter(X[mask], Y[mask], Z[mask], 
                       c=vals[mask], cmap='jet', alpha=0.8,
                       vmin=-vmax, vmax=vmax, marker='o', s=15)
                   
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    fig.colorbar(p, ax=ax, shrink=0.7)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {filename}")

def save_vtk(filename, arr_3d, dx, dy, dz):
    """
    Saves a 3D array in Legacy VTK ASCII format.
    """
    Nz_loc, Ny_loc, Nx_loc = arr_3d.shape
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Ginzburg-Landau 3D Data\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {Nx_loc} {Ny_loc} {Nz_loc}\n")
        f.write("ORIGIN 0 0 0\n")
        f.write(f"SPACING {dx} {dy} {dz}\n")
        f.write(f"POINT_DATA {Nx_loc*Ny_loc*Nz_loc}\n")
        
        f.write("SCALARS Real_Part float 1\n")
        f.write("LOOKUP_TABLE default\n")
        np.savetxt(f, np.real(arr_3d).flatten(), fmt='%.6f')

        f.write("SCALARS Imag_Part float 1\n")
        f.write("LOOKUP_TABLE default\n")
        np.savetxt(f, np.imag(arr_3d).flatten(), fmt='%.6f')
    print(f"  Exported VTK file: {filename}")

# ---- Expand q_rec and q_true to full mesh (with zeros on boundary) ----
q_rec_full = np.zeros((Nz+1, Ny+1, Nx+1), dtype=complex)
q_rec_full[1:-1, 1:-1, 1:-1] = q_rec

q_true_full_plot = np.zeros((Nz+1, Ny+1, Nx+1), dtype=complex)
q_true_full_plot[1:-1, 1:-1, 1:-1] = q_true

# ====================================================================
#   U(T): Real part
# ====================================================================
print("\n--- 3D Scatter: Re(U) ---")
plot_3d_scatter(u_final[-1],              "Re(u_rec(T))",       "figs/ReU_rec_3D_scatter.pdf",  part='real')
plot_3d_scatter(u_meas[-1],               "Re(u_meas(T))",      "figs/ReU_meas_3D_scatter.pdf", part='real')
plot_3d_scatter(u_final[-1] - u_meas[-1], "Re(u_rec - u_meas)", "figs/ReU_diff_3D_scatter.pdf", part='real')

# ====================================================================
#   U(T): Imaginary part
# ====================================================================
print("\n--- 3D Scatter: Im(U) ---")
plot_3d_scatter(u_final[-1],              "Im(u_rec(T))",       "figs/ImU_rec_3D_scatter.pdf",  part='imag')
plot_3d_scatter(u_meas[-1],               "Im(u_meas(T))",      "figs/ImU_meas_3D_scatter.pdf", part='imag')
plot_3d_scatter(u_final[-1] - u_meas[-1], "Im(u_rec - u_meas)", "figs/ImU_diff_3D_scatter.pdf", part='imag')

# ====================================================================
#   q: Real part
# ====================================================================
print("\n--- 3D Scatter: Re(q) ---")
plot_3d_scatter(q_rec_full,                        "Re(q_rec)",          "figs/Req_rec_3D_scatter.pdf",  part='real')
plot_3d_scatter(q_true_full_plot,                   "Re(q_true)",         "figs/Req_true_3D_scatter.pdf", part='real')
plot_3d_scatter(q_rec_full - q_true_full_plot,      "Re(q_rec - q_true)", "figs/Req_diff_3D_scatter.pdf", part='real')

# ====================================================================
#   q: Imaginary part
# ====================================================================
print("\n--- 3D Scatter: Im(q) ---")
plot_3d_scatter(q_rec_full,                        "Im(q_rec)",          "figs/Imq_rec_3D_scatter.pdf",  part='imag')
plot_3d_scatter(q_true_full_plot,                   "Im(q_true)",         "figs/Imq_true_3D_scatter.pdf", part='imag')
plot_3d_scatter(q_rec_full - q_true_full_plot,      "Im(q_rec - q_true)", "figs/Imq_diff_3D_scatter.pdf", part='imag')

# ====================================================================
#   VTK Export
# ====================================================================
print("\nExporting volumetric data to VTK for ParaView...")
save_vtk("figs/u_rec.vtk",  u_final[-1],                   dx, dy, dz)
save_vtk("figs/u_meas.vtk", u_meas[-1],                    dx, dy, dz)
save_vtk("figs/u_diff.vtk", u_final[-1] - u_meas[-1],      dx, dy, dz)
save_vtk("figs/q_rec.vtk",    q_rec_full,                     dx, dy, dz)
save_vtk("figs/q_true.vtk",   q_true_full_plot,               dx, dy, dz)
save_vtk("figs/q_diff.vtk",   q_rec_full - q_true_full_plot,  dx, dy, dz)
print("Export finished!")