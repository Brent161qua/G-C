import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

H0      = 67.4          # km/s/Mpc
t_H_Gyr = 977.8 / H0    # Hubble time in Gyr (= 1/H0)

# Model parameters as in table from Planck release 2018
# Omega_k derived as 1 - Omega_m - Omega_r - Omega_Lambda
models = {
    r"$\Lambda$CDM":         {"Om": 0.315, "Or": 9.2e-5, "OL": 0.685, "color": "black",     "ls": "-"},
    "Einstein–de Sitter":    {"Om": 1.0,   "Or": 0.0,    "OL": 0.0,   "color": "firebrick", "ls": "--"},
    "Open matter-dominated": {"Om": 0.3,   "Or": 0.0,    "OL": 0.0,   "color": "steelblue", "ls": "--"},
}
for name, p in models.items():
    p["Ok"] = 1.0 - p["Om"] - p["Or"] - p["OL"]


# Perform the integral calculation
def integrand(z, Om, Or, OL, Ok):
    zp1 = 1.0 + z
    H2  = Or * zp1**4 + Om * zp1**3 + Ok * zp1**2 + OL
    return 1.0 / (zp1 * np.sqrt(np.maximum(H2, 0.0)))

def t_of_z(z, p):
    """Cosmic time at redshift z in units of t_H = 1/H0."""
    result, _ = quad(integrand, z, 1e5,
                     args=(p["Om"], p["Or"], p["OL"], p["Ok"]),
                     limit=300, epsrel=1e-9)
    return result


# Compute current age of the universe by a=1, z=0
print("Current age of the Universe (a = 1, z = 0):")
print("-" * 50)
t0 = {}
for name, p in models.items():
    t0[name] = t_of_z(0.0, p)
    print(f"  {name:28s}  t0 = {t0[name] * t_H_Gyr:.2f} Gyr")
print("-" * 50)
print(f"  (Hubble time t_H = {t_H_Gyr:.2f} Gyr)")

# Compute recombination time
z_rec = 1100
for name, p in models.items():
    t_rec = t_of_z(z_rec, p) * t_H_Gyr
    print(f"{name:28s}: recombination at t ≈ {t_rec:.6f} Gyr")
print("-" * 50)

# Datapoints for positive z (from big bang up untill now)
z_past = np.logspace(3, 0, 600)          # z = 1000 → 1
z_near = np.linspace(1.0, 0.0, 200)      # z = 1    → 0  (finer near today)
z_past_full = np.concatenate([z_past, z_near[1:]])
a_past = 1.0 / (1.0 + z_past_full)

# Future: extend using a(t) from t0 forward
# For the future we parametrise directly in time: pick t > t0 and solve for a
# using da/dt = a * H0 * E(a)  →  integrate forward from a=1
from scipy.integrate import solve_ivp

def E_func(a, Om, Or, OL, Ok):
    """Dimensionless Hubble parameter E(a) = H(a)/H0."""
    val = (Or * a**-4 + Om * a**-3 + Ok * a**-2 + OL)
    return np.sqrt(np.maximum(val, 0.0))

def integrate_future(p, t0_tH, a_end=8.0, n=1000):
    """Integrate a(t) forward from a=1 (today) to a=a_end."""
    Om, Or, OL, Ok = p["Om"], p["Or"], p["OL"], p["Ok"]
    def rhs(t, y):
        a = max(y[0], 1e-15)
        return [a * E_func(a, Om, Or, OL, Ok)]
    # estimate end time: generous upper bound
    t_end = t0_tH + 4.0
    sol = solve_ivp(rhs, [t0_tH, t_end], [1.0],
                    method='RK45', dense_output=True,
                    rtol=1e-10, atol=1e-12,
                    max_step=(t_end - t0_tH) / n)
    t_fut = np.linspace(t0_tH, t_end, n)
    a_fut = sol.sol(t_fut)[0]
    # trim to a <= a_end
    mask = a_fut <= a_end
    return t_fut[mask], a_fut[mask]


# Assemble full curves (past + future) for each model
print("\nComputing curves...")
curves = {}
for name, p in models.items():
    t_past = np.array([t_of_z(z, p) for z in z_past_full])
    t_fut, a_fut = integrate_future(p, t0[name])
    curves[name] = {
        "t": np.concatenate([t_past, t_fut[1:]]),
        "a": np.concatenate([a_past, a_fut[1:]]),
    }


# Plot
fig, ax = plt.subplots(figsize=(10, 6))

for name, p in models.items():
    ax.plot(curves[name]["t"],
            curves[name]["a"],
            color=p["color"], ls=p["ls"], lw=3, label=name)


# a = 1 today
ax.axhline(1.0, color="grey", lw=2, ls=":", label = "a=0, today's value")

ax.tick_params(labelsize=16)
ax.set_xlabel(r'$t(z)\;/\;t_H$', fontsize=18)
ax.set_ylabel(r"Scale factor a", fontsize=18)
ax.set_title(
    r"Evolution of the Universe",
    fontsize=20)
ax.legend(fontsize=14, loc="upper left", framealpha=0.9)
ax.set_xlim(0, 2.5)
ax.set_ylim(bottom=0, top=4)

ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)

plt.tight_layout()
plt.savefig("friedmann.png", dpi=150, bbox_inches="tight")
print("Saved friedmann.png")
plt.show()


# Add the phantom energy models-----------------------
phantom_models = {
    r"$\Lambda$CDM": models[r"$\Lambda$CDM"] | {"w": -1.0},
    r"Phantom ($w = -1.1$)": {"Om": 0.315, "Or": 9.2e-5, "OL": 0.685, "Ok": 0.0, "w": -1.1, "color": "steelblue",
                              "ls": "--"},
    r"Phantom ($w = -2.0$)": {"Om": 0.315, "Or": 9.2e-5, "OL": 0.685, "Ok": 0.0, "w": -2.0, "color": "firebrick",
                              "ls": "--"},
}


# Redefine the functions with omega as a variable
def E_func_w(a, Om, Or, OL, Ok, w):
    """Dimensionless Hubble parameter E(a) = H(a)/H0, with general w."""
    a = max(a, 1e-15)
    val = Or * a ** -4 + Om * a ** -3 + Ok * a ** -2 + OL * a ** (-3.0 * (1.0 + w))
    return np.sqrt(max(val, 0.0))


def integrate_future_w(p, t0_tH, n=2000):
    """Integrate a(t) forward from a=1 (today), stopping at Big Rip or a=50."""
    Om, Or, OL, Ok, w = p["Om"], p["Or"], p["OL"], p["Ok"], p.get("w", -1.0)

    # Estimate Big Rip time for phantom energy (w < -1)
    if w < -1.0 and OL > 0:
        delta_t_rip = (2.0 / (3.0 * np.sqrt(OL) * abs(1.0 + w)))
        t_end = t0_tH + delta_t_rip * 0.9999  # stop just before the rip
    else:
        t_end = t0_tH + 4.0  # integrate well into the future

    def rhs(t, y):
        a = max(y[0], 1e-15)
        return [a * E_func_w(a, Om, Or, OL, Ok, w)]

    sol = solve_ivp(rhs, [t0_tH, t_end], [1.0],
                    method='RK45', dense_output=True,
                    rtol=1e-10, atol=1e-12,
                    max_step=(t_end - t0_tH) / n)
    t_arr = np.linspace(t0_tH, t_end, n)
    a_arr = sol.sol(t_arr)[0]
    return t_arr, a_arr


# Compute t0 for each phantom model and Big Rip times
t0_phantom = {}
t_rip = {}

print("\nPhantom energy models:")
print("-" * 50)
for name, p in phantom_models.items():
    t0_phantom[name] = t_of_z(0.0, p)
    w = p.get("w", -1.0)
    if w < -1.0:
        OL = p["OL"]
        delta_t = 2.0 / (3.0 * np.sqrt(OL) * abs(1.0 + w))
        t_rip[name] = t0_phantom[name] + delta_t
        print(f"  {name:30s}  t0 = {t0_phantom[name] * t_H_Gyr:.2f} Gyr  |  "
              f"Big Rip at t = {t_rip[name] * t_H_Gyr:.2f} Gyr "
              f"(+{delta_t * t_H_Gyr:.2f} Gyr from now)")
    else:
        print(f"  {name:30s}  t0 = {t0_phantom[name] * t_H_Gyr:.2f} Gyr  |  no Big Rip")
print("-" * 50)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))

for name, p in phantom_models.items():
    t_fut, a_fut = integrate_future_w(p, t0_phantom[name])
    # also show the past for ΛCDM
    if name == r"$\Lambda$CDM":
        t_past = np.array([t_of_z(z, p) for z in z_past_full])
        t_plot = np.concatenate([t_past, t_fut[1:]])
        a_plot = np.concatenate([a_past, a_fut[1:]])
    else:
        t_plot, a_plot = t_fut, a_fut

    ax.plot(t_plot * t_H_Gyr, a_plot,
            color=p["color"], ls=p["ls"], lw=2.5, label=name)

    # Mark Big Rip with a vertical line
    if name in t_rip:
        ax.axvline(t_rip[name] * t_H_Gyr,
                   color=p["color"], lw=1.2, ls=":", alpha=0.7)

# Mark today
ax.axhline(1.0, color="grey", lw=1.2, ls=":", alpha=0.6)
ax.text(0.3, 1.05, r"$a = 1$  (today)", color="grey", fontsize=9)
ax.axvline(t0_phantom[r"$\Lambda$CDM"] * t_H_Gyr,
           color="black", lw=0.9, ls="--", alpha=0.4)

ax.tick_params(labelsize=16)
ax.set_xlabel(r"Cosmic time $t$  [Gyr]", fontsize=18)
ax.set_ylabel(r"Scale factor $a(t)$", fontsize=18)
ax.set_title("Big rip in the presence of phantom energy", fontsize=20)
ax.legend(fontsize=14, loc="upper left", framealpha=0.9)
ax.set_xlim(0, 40)
ax.set_ylim(0, 10)
ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)

plt.tight_layout()
plt.savefig("phantom.png", dpi=150)
plt.show()