import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
 
# Load data
df = pd.read_csv("Skyserver_SQL_2a.csv")
df.columns = df.columns.str.strip()
g = df["color_g"].values.astype(float)
r = df["color_r"].values.astype(float)
 
# Compute g - r colour index
color = g - r
 
# Basic quality cut
mask = np.isfinite(color) & (color > -1) & (color < 5)
color = color[mask]
 
# Plot
fig, ax = plt.subplots(figsize=(9, 6))
 
bins = np.linspace(color.min(), color.max(), 500)
ax.hist(color, bins=bins, color="steelblue", edgecolor="none")

ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel("$g - r$", fontsize=16)
ax.set_ylabel("Number of galaxies", fontsize=16)
ax.set_title("Bimodal Colour Distribution", fontsize=20)
ax.set_xlim(0, 1)
ax.legend()
 
plt.tight_layout()
plt.savefig("galaxy_color_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
 