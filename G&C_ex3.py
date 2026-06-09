import numpy as np
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt

# physical constants in CGS + eV)
G = 6.674e-8  # gravitational constant   [cm^3 g^-1 s^-2]
c = 2.998e10  # speed of light           [cm/s]
h = 6.626e-27  # Planck constant          [erg·s]
kB = 1.381e-16  # Boltzmann constant      [erg/K]
sigma = 5.671e-5  # Stefan–Boltzmann      [erg cm^-2 s^-1 K^-4]
eV = 1.602e-12  # 1 eV in erg


M_sun = 1.989e33  # solar mass [g]
M = 5*1e8 * M_sun  # black hole mass
mdot = 3.5*1e26  # accretion rate [g/s]  (~1 M_sun/yr, sub-Eddington)

r_in = 6.0 * G * M / c ** 2  # ISCO = 3 r_s
r_out = 1e5 * r_in  # outer disc truncation

# create r and nu grid for calculation + plotting
r = np.logspace(np.log10(r_in), np.log10(r_out), 2000)
nu = np.logspace(11, 17, 500)  # Hz

# temperature profile
T = (3 * G * M * mdot / (8 * np.pi * sigma * r ** 3) * (1 - np.sqrt(r_in / r))) ** 0.25


def Bnu(nu, T):
    """Full Planck function B_nu(T) for scalar nu and array T [erg/s/cm^2/Hz/sr]."""
    x = h * nu / (kB * T)
    x = np.clip(x, 1e-300, 700)  # avoid overflow / division by zero
    return (2 * h * nu ** 3 / c ** 2) / (np.exp(x) - 1)


# Integrate L_nu = 2 pi^2 * integral(r * B_nu(T(r)) dr)
Lnu = []
for n in nu:
    integrand = r * Bnu(n, T)
    Lnu.append(trapezoid(integrand, r))
Lnu = 2 * np.pi ** 2 * np.array(Lnu)
Lnu_norm = Lnu / Lnu.max()

# Peak T
kT_max_eV = kB * T.max() / eV

# Convert frequency axis to energy in eV
E_eV = h * nu / eV


# Anchor for plotting dashed lines
def make_ref_line(E_anchor, shape_fn, E_lo, E_hi):
    """
    Anchor shape_fn(E) to Lnu_norm at E_anchor.
    If Lnu_norm < 1e-7 there, walk left until we find signal.
    """
    idx = np.argmin(np.abs(E_eV - E_anchor))
    while Lnu_norm[idx] < 1e-7 and idx > 0:
        idx -= 1
    scale = Lnu_norm[idx] / shape_fn(E_eV[idx])
    mask = (E_eV >= E_lo) & (E_eV <= E_hi)
    return E_eV[mask], scale * shape_fn(E_eV[mask])


E2_x, E2_y = make_ref_line(10 ** -3, lambda E: E ** 2, 10 ** -4.5, 10 ** -1.8)
E13_x, E13_y = make_ref_line(10 ** -1, lambda E: E ** (1 / 3), 10 ** -2.5, 10 ** 1.5)
Ew_x, Ew_y = make_ref_line(10 ** 1.5, lambda E: np.exp(-E / kT_max_eV), 10 ** 0.5, 10 ** 2.5)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))

ax.loglog(E_eV, Lnu_norm, 'k', lw=3, label=r'$L_\nu$ full spectrum')
ax.loglog(E2_x, E2_y, 'b--', lw=2, label=r'$L_\nu \propto \nu^{2}$')
ax.loglog(E13_x, E13_y, 'r--', lw=2, label=r'$L_\nu \propto \nu^{1/3}$')
ax.loglog(Ew_x, Ew_y, 'y--', lw=2, label=r'$L_\nu \propto e^{-h\nu/kT}$')

ax.tick_params(axis='both', labelsize=14)
ax.set_xlabel(r'$E = h\nu$  [eV]', fontsize=16)
ax.set_ylabel(r'$L_\nu\,/\,L_{\nu,\mathrm{max}}$', fontsize=16)
ax.set_title('Thin AGN accretion disk spectrum', fontsize=18)
ax.legend(fontsize=14)
ax.set_ylim(10**(-5), 3)
ax.set_xlim(10**(-3.4), 10**(2.5))
ax.grid(True, which='both', ls=':', lw=0.4, alpha=0.6)

plt.tight_layout()
plt.savefig('disc_spectrum.png', dpi=150, bbox_inches='tight')
print("Saved disc_spectrum.png")
plt.show()