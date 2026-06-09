import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("Skyserver_SQL_2a_mag.csv")
df.columns = df.columns.str.strip()

g = df["color_g"].values.astype(float)
r = df["color_r"].values.astype(float)
M_r = df["M_r"].values.astype(float)

# Compute g - r colour index
color = g - r

# Basic quality cut
mask = np.isfinite(color) & np.isfinite(M_r)
color = color[mask]
M_r = M_r[mask]

# Print magnitude range
print(f"M_r minimum: {M_r.min():.3f}")
print(f"M_r maximum: {M_r.max():.3f}")

bins = np.linspace(0, 1, 50)

# ── Figure 1: 6 magnitude bins ────────────────────────────────────────────────
mag_bins = [(-23, -22), (-22, -21), (-21, -20), (-20, -19), (-19, -18), (-18, -17)]

fig1, axes = plt.subplots(2, 3, figsize=(13, 8))
axes = axes.flatten()

for ax, (mag_lo, mag_hi) in zip(axes, mag_bins):
    sel = (M_r >= mag_lo) & (M_r < mag_hi)
    c = color[sel]

    ax.tick_params(axis='both', labelsize=18)
    ax.set_title(f"${mag_lo} < M_r < {mag_hi}$  (N = {sel.sum():,})", fontsize=18)
    ax.set_xlabel("$g - r$", fontsize=18)
    ax.set_ylabel("Number of galaxies", fontsize=18)
    ax.set_xlim(0, 1)

    if sel.sum() < 10:
        ax.text(0.5, 0.5, "Too few galaxies", ha="center", va="center",
                transform=ax.transAxes)
        continue

    ax.hist(c, bins=bins, color="steelblue", edgecolor="none")

fig1.suptitle("Bimodal Colour Distribution with Magnitude Bin", fontsize=22)
fig1.tight_layout()
fig1.savefig("galaxy_color_mag.png", dpi=150, bbox_inches="tight")

# ── Figure 2: verification plot ───────────────────────────────────────────────
fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5))

# Left: no binning
ax_l.hist(color, bins=bins, color="steelblue", edgecolor="none")
ax_l.set_title("All galaxies (no magnitude cut)")
ax_l.set_xlabel("$g - r$")
ax_l.set_ylabel("Number of galaxies")
ax_l.set_xlim(0, 1)

# Right: broad bin -17 to -8
sel_broad = (M_r >= -17) & (M_r < -8)
ax_r.hist(color[sel_broad], bins=bins, color="steelblue", edgecolor="none")
ax_r.set_title(f"$-17 < M_r < -8$  (N = {sel_broad.sum():,})")
ax_r.set_xlabel("$g - r$")
ax_r.set_ylabel("Number of galaxies")
ax_r.set_xlim(0, 1)

fig2.suptitle("Verification Plot", fontsize=14)
fig2.tight_layout()
fig2.savefig("galaxy_color_verification.png", dpi=150, bbox_inches="tight")

plt.show()