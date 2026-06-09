import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.integrate import cumulative_trapezoid

xi0 = 1e-6          # avoid singularity at 0
psi0 = 0.0          # rho = rho0 → psi = 0
dpsi0 = 0.0         # symmetry condition

xi_max = 100
xi_eval = np.logspace(-6, 2, 2000)

k = 1.3806e-16      # erg/K
m_p = 1.6726e-24    # g
mu = 2.0            # dimensionless (molecular hydrogen)
T = 200             # K
a = np.sqrt(k * T / (mu * m_p))

# Use lane emden equation to solve differential equation
# From (1.11) in r space to psi and xi space
def lane_emden(xi, y):
    psi, dpsi = y

    if xi == 0:
        return [dpsi, 0]

    d2psi = - (2/xi) * dpsi + np.exp(-psi)      # d2psi/dξ2 = −2/ξ dpsi/dξ e^−psi
    return [dpsi, d2psi]


# Solve differential equation
sol = solve_ivp(
    lane_emden,
    [xi0, xi_max],
    [psi0, dpsi0],
    t_eval=xi_eval,
    rtol=1e-8,
    atol=1e-10)

xi = sol.t
psi = sol.y[0]

# Numerical density: rho / rho0
rho_num = np.exp(-psi)


# Import the other density distributions in xi space (analytically converted with r = r_s * xi)

# Singular isothermal sphere
rho_iso = 2 / (xi**2)

# NFW profile
rho_nfw = xi**(-1) * (1 + xi)**(-2)

# King profile
rho_king = 1 / (1 + (xi/3)**2)**(3/2)



# circular rotation curves -------------------------------------
def mass_dimensionless(xi, rho):
    integrand = xi**2 * rho
    M_tilde = cumulative_trapezoid(integrand, xi, initial=0)
    return M_tilde


def rotation_curve_dimensionless(M_tilde, xi):
    return np.sqrt(M_tilde / xi)


# Compute dimensionless masses
M_num  = mass_dimensionless(xi, rho_num)
M_iso  = mass_dimensionless(xi, rho_iso)
M_nfw  = mass_dimensionless(xi, rho_nfw)
M_king = mass_dimensionless(xi, rho_king)

# Compute rotation curves
v_num  = rotation_curve_dimensionless(M_num, xi)
v_iso  = rotation_curve_dimensionless(M_iso, xi)
v_nfw  = rotation_curve_dimensionless(M_nfw, xi)
v_king = rotation_curve_dimensionless(M_king, xi)


# Plot densities
plt.figure(figsize=(8, 7))

plt.loglog(xi, rho_num, color= "blue", label='Numerical solution', linewidth=3)
plt.loglog(xi, rho_iso, color = "red", linestyle = '--', label='Singular isothermal sphere', linewidth=3)
plt.loglog(xi, rho_nfw, color = "green", label='NFW profile', linewidth=3)
plt.loglog(xi, rho_king, color = "orange", linestyle = '--', label='King profile', linewidth=3)

plt.tick_params(labelsize=16)
plt.xlabel(r'$r / r_s$', fontsize=18)
plt.ylabel(r'$\rho / \rho_0$', fontsize=18)

plt.xlim(1e-2, 1e2)
plt.ylim(1e-4, 1e2)

plt.legend(fontsize=14)
plt.grid(True, which="both", ls="--", alpha = 0.3)

plt.title("Density profiles comparison", fontsize=20)
plt.tight_layout()
plt.savefig("Density_profiles.png", dpi=300)
plt.show()


# Plot velocities
plt.figure(figsize=(8,7))

plt.loglog(xi, v_num, color= "blue",  label='Numerical solution', linewidth=3)
plt.loglog(xi, v_iso, color = "red", linestyle = '--',  label='Singular isothermal sphere', linewidth=3)
plt.loglog(xi, v_nfw, color = "green", label='NFW', linewidth=3)
plt.loglog(xi, v_king, color = "orange",  linestyle = '--', label='King', linewidth=3)

plt.tick_params(labelsize=16)
plt.xlabel(r'$r / r_s$', fontsize=18)
plt.ylabel(r'$v_c(r)/a$', fontsize=18)
plt.xlim(1e-1, 1e2)
plt.ylim(10**(-1.5), 5)
plt.legend(fontsize=14)
plt.grid(True)

plt.title("Circular rotation curves ", fontsize=20)
plt.tight_layout()
plt.savefig("Circular_rotation_curves.png", dpi=300)
plt.show()



# Evaluate r dependance of all rotation curves at 1e-1---------------------------

xi_test = 1e-1

# ensure xi is an array for consistent indexing
xi_arr = xi

# interpolate M_tilde at xi = 0.1 (because xi grid may not hit exactly)
from scipy.interpolate import interp1d

def eval_at_xi(M_tilde):
    M_interp = interp1d(xi_arr, M_tilde, kind='linear', fill_value="extrapolate")
    return M_interp(xi_test)

# evaluate dimensionless masses at xi = 0.1
M_num_test  = eval_at_xi(M_num)
M_iso_test  = eval_at_xi(M_iso)
M_nfw_test  = eval_at_xi(M_nfw)
M_king_test = eval_at_xi(M_king)

# dimensionless velocities v/a = sqrt(M/xi)
v_num  = np.sqrt(M_num_test / xi_test)
v_iso  = np.sqrt(M_iso_test / xi_test)
v_nfw  = np.sqrt(M_nfw_test / xi_test)
v_king = np.sqrt(M_king_test / xi_test)

# print results
print(f"At r/rs = {xi_test}:")
print(f"Numerical:  v/a = {v_num:.4f}")
print(f"Isothermal: v/a = {v_iso:.4f}")
print(f"NFW:        v/a = {v_nfw:.4f}")
print(f"King:       v/a = {v_king:.4f}")