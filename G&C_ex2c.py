import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("Skyserver_SQL_2c.csv")
df.columns = df.columns.str.strip()

ha = df["h_alpha_flux"].values.astype(float)
oi = df["oi_6300_flux"].values.astype(float)
oiii = df["oiii_5007_flux"].values.astype(float)
oii = df["oii_3727_flux"].values.astype(float)

# Require all fluxes to be positive
mask = (ha > 0) & (oi > 0) & (oiii > 0) & (oii > 0)
x = np.log10(oi[mask] / ha[mask])  # log([OI]/Hα)
y = np.log10(oiii[mask] / oii[mask])  # log([OIII]/[OII])

print(f"Galaxies after quality cut: {mask.sum():,} / {len(mask):,}")

# ── Demarcation lines ─────────────────────────────────────────────────────────
# Line 1 (curved lower boundary): y = -1.701*x - 2.163
# Line 2 (linear upper boundary): y = 1.0*x + 0.7

x_line = np.linspace(-3.0, 0.5, 500)

y_line1 = -1.701 * x_line - 2.163  # lower boundary
y_line2 = 1.0 * x_line + 0.7  # upper boundary (separates LINER from Seyfert)

# ── Classify points ───────────────────────────────────────────────────────────
# HII + Composites: y < line1
hii_mask = y < (-1.701 * x - 2.163)

# LINERs: above line1 AND below line2
liner_mask = (y >= (-1.701 * x - 2.163)) & (y < (1.0 * x + 0.7))

# Seyferts: above line1 AND above line2
seyfert_mask = (y >= (-1.701 * x - 2.163)) & (y >= (1.0 * x + 0.7))

print(f"  HII/Composite : {hii_mask.sum():,}")
print(f"  LINER         : {liner_mask.sum():,}")
print(f"  Seyfert       : {seyfert_mask.sum():,}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))

ax.scatter(x[hii_mask], y[hii_mask], s=1, color="blue",
           linewidths=0, label="HII / Composite")
ax.scatter(x[liner_mask], y[liner_mask], s=1, color="red",
           linewidths=0, label="LINER")
ax.scatter(x[seyfert_mask], y[seyfert_mask], s=1, color="black",
           linewidths=0, label="Seyfert")

# Demarcation lines
ax.plot(x_line, y_line1, color="black", lw=1.5, linestyle="-",
        label=r"Condition 1")
ax.plot(x_line, y_line2, color="black", lw=1.5, linestyle="--",
        label=r"Condition 2")
ax.axhline(0, color="grey", lw=1.5, alpha=0.5)

ax.tick_params(axis='both', labelsize=17)
ax.set_xlim(-2.5, 0.5)
ax.set_ylim(-1.5, 1.5)
ax.set_xlabel(r"$\log(\mathrm{[O\,I]}\,\lambda6300\,/\,\mathrm{H}\alpha)$", fontsize=19)
ax.set_ylabel(r"$\log(\mathrm{[O\,III]}\,\lambda5007\,/\,\mathrm{[O\,II]}\,\lambda3727)$", fontsize=19)
ax.set_title("BPT Diagnostic Diagram", fontsize= 21)

leg = ax.legend(fontsize=14, markerscale=6, loc="upper right")

plt.tight_layout()
plt.savefig("bpt_diagnostic.png", dpi=150, bbox_inches="tight")
plt.show()