import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("Skyserver_SQL_2b.csv")
df.columns = df.columns.str.strip()

ha = df["h_alpha_flux"].values.astype(float)
hb = df["h_beta_flux"].values.astype(float)
oiii = df["oiii_5007_flux"].values.astype(float)
nii = df["nii_6584_flux"].values.astype(float)

# Compute log ratios; require all fluxes to be positive
mask = (ha > 0) & (hb > 0) & (oiii > 0) & (nii > 0)
x = np.log10(nii[mask] / ha[mask])
y = np.log10(oiii[mask] / hb[mask])

print(f"Galaxies after quality cut: {mask.sum():,} / {len(mask):,}")

# ── Demarcation lines ─────────────────────────────────────────────────────────
x_kauffmann = np.linspace(-2.5, 0.0, 500)  # asymptote at x = 0.05
x_kewley = np.linspace(-2.5, 0.4, 500)  # asymptote at x = 0.47

y_kauffmann = 0.61 / (x_kauffmann - 0.05) + 1.3
y_kewley = 0.61 / (x_kewley - 0.47) + 1.19


# ── Classify scatter points ───────────────────────────────────────────────────
# Evaluate Kauffmann and Kewley at each data point's x value.
# Points with x >= 0.05 are above the Kauffmann asymptote (not star-forming).
# Points with x >= 0.47 are above the Kewley asymptote (AGN by default).

def y_kauffmann_at(xv):
    return 0.61 / (xv - 0.05) + 1.3


def y_kewley_at(xv):
    return 0.61 / (xv - 0.47) + 1.19


# Star-forming: below Kauffmann line (x must be < 0.05 for the line to exist)
sf_mask = (x < 0.05) & (y < y_kauffmann_at(x))

# AGN: above Kewley line (x must be < 0.47 for the line to exist)
agn_mask = (x < 0.47) & (y > y_kewley_at(x))
# Also include everything to the right of the Kewley asymptote as AGN
agn_mask |= (x >= 0.47)

# Composite: everything in between
comp_mask = ~sf_mask & ~agn_mask

# ── Fill between the two lines ────────────────────────────────────────────────
# Build a common x grid over the overlap region of both lines
x_fill = np.linspace(-2.5, 0.0, 500)
y_fill_kauffmann = 0.61 / (x_fill - 0.05) + 1.3
y_fill_kewley = 0.61 / (x_fill - 0.47) + 1.19

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))

# Scatter: star-forming, composite, AGN
ax.scatter(x[sf_mask], y[sf_mask], s=1, color="blue",
           linewidths=0, label="Star-forming")
ax.scatter(x[comp_mask], y[comp_mask], s=1, color="black",
           linewidths=0, label="Composite")
ax.scatter(x[agn_mask], y[agn_mask], s=1, color="red",
           linewidths=0, label="AGN")

# Shaded composite region between the two lines
ax.fill_between(x_fill, y_fill_kauffmann, y_fill_kewley,
                where=(y_fill_kewley > y_fill_kauffmann),
                color="gray", alpha=0.2, zorder=0)

# Demarcation lines
ax.plot(x_kauffmann, y_kauffmann, color="black", lw=1.5,
        label="Kauffmann et al. (2003)")
ax.plot(x_kewley, y_kewley, color="black", lw=1.5,
        linestyle="--", label="Kewley et al. (2001)")

ax.tick_params(axis='both', labelsize=17)
ax.set_xlim(-2.5, 1)
ax.set_ylim(-1.5, 1.5)
ax.set_xlabel(r"$\log(\mathrm{[N\,II]}\,\lambda6584\,/\,\mathrm{H}\alpha)$", fontsize=19)
ax.set_ylabel(r"$\log(\mathrm{[O\,III]}\,\lambda5007\,/\,\mathrm{H}\beta)$", fontsize=19)
ax.set_title("BPT Diagram", fontsize=21)

# Legend: make markers larger for readability
leg = ax.legend(fontsize=14, markerscale=6)

plt.tight_layout()
plt.savefig("bpt_diagram.png", dpi=150, bbox_inches="tight")
plt.show()