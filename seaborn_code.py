import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

restaurant_df = sns.load_dataset("tips")
flowers_df = sns.load_dataset("iris")

print("=== Generating Seaborn Statistical Plots ===")

fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(data=restaurant_df, x="total_bill", kde=True, color="teal", ax=ax)
ax.set_title("Total Bill Distribution with KDE")
fig.savefig("seaborn_histplot.png")
plt.close(fig)
print("1. Saved seaborn_histplot.png")

fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(data=restaurant_df, x="day", y="total_bill", hue="sex", palette="Set3", ax=ax)
ax.set_title("Total Bill Breakdown by Day and Gender")
fig.savefig("seaborn_boxplot.png")
plt.close(fig)
print("2. Saved seaborn_boxplot.png")

fig, ax = plt.subplots(figsize=(10, 6))
sns.violinplot(data=restaurant_df, x="day", y="total_bill", hue="sex", split=True, palette="muted", ax=ax)
ax.set_title("Density Distribution of Total Bill by Day and Gender")
fig.savefig("seaborn_violinplot.png")
plt.close(fig)
print("3. Saved seaborn_violinplot.png")

fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(
    data=restaurant_df,
    x="total_bill",
    y="tip",
    hue="time",
    style="time",
    size="size",
    palette="deep",
    ax=ax
)
ax.set_title("Tip Amount vs Total Bill")
fig.savefig("seaborn_scatterplot.png")
plt.close(fig)
print("4. Saved seaborn_scatterplot.png")

fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = restaurant_df.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap="viridis", fmt=".2f", linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Heatmap (Tips Data)")
fig.savefig("seaborn_heatmap.png")
plt.close(fig)
print("5. Saved seaborn_heatmap.png")

pair_grid = sns.pairplot(flowers_df, hue="species", markers=["o", "s", "D"], palette="husl")
pair_grid.figure.suptitle("Iris Feature Pairwise Relationships", y=1.02)
pair_grid.savefig("seaborn_pairplot.png")
plt.close("all")
print("6. Saved seaborn_pairplot.png")

print("\nAll Seaborn plots created successfully.")
