import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(seed=42)

t_vals = np.linspace(0, 10, 100)
wave_sin = np.sin(t_vals)
wave_cos = np.cos(t_vals)

groups = ['Group A', 'Group B', 'Group C', 'Group D', 'Group E']
scores = [23, 45, 12, 67, 34]

pts_x = rng.random(50) * 10
pts_y = rng.random(50) * 50
pts_area = rng.random(50) * 100 + 20

dist_sample = rng.normal(loc=50, scale=15, size=500)

segment_names = ['Apples', 'Bananas', 'Cherries', 'Dates', 'Elderberries']
segment_shares = [30, 25, 20, 15, 10]
segment_palette = ['gold', 'yellowgreen', 'lightcoral', 'lightskyblue', 'violet']

print("=== Generating Matplotlib Visualizations ===")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_vals, wave_sin, label='Sin(t)', color='navy', linestyle='-', linewidth=2)
ax.plot(t_vals, wave_cos, label='Cos(t)', color='crimson', linestyle='--', linewidth=2)
ax.set_title('Trigonometric Waves: Sine & Cosine', fontsize=14)
ax.set_xlabel('Angle (radians)', fontsize=12)
ax.set_ylabel('Amplitude', fontsize=12)
ax.legend(loc='upper right')
ax.grid(True)
fig.savefig('matplotlib_line_plot.png')
plt.close(fig)
print("1. Saved matplotlib_line_plot.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(groups, scores, color='slateblue', alpha=0.8, edgecolor='black', label='Metrics')
ax.set_title('Bar Chart: Metrics Across Groups', fontsize=14)
ax.set_xlabel('Groups', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.legend(loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.7)
fig.savefig('matplotlib_bar_plot.png')
plt.close(fig)
print("2. Saved matplotlib_bar_plot.png")

fig, ax = plt.subplots(figsize=(8, 5))
scatter_artist = ax.scatter(
    pts_x, pts_y, s=pts_area, c=pts_y, cmap='plasma', alpha=0.75, edgecolors='black', label='Observations'
)
ax.set_title('Scatter Distribution: X vs Y', fontsize=14)
ax.set_xlabel('Variable X', fontsize=12)
ax.set_ylabel('Variable Y', fontsize=12)
ax.legend(loc='upper left')
fig.colorbar(scatter_artist, ax=ax, label='Y Magnitude')
ax.grid(True)
fig.savefig('matplotlib_scatter_plot.png')
plt.close(fig)
print("3. Saved matplotlib_scatter_plot.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(dist_sample, bins=25, color='darkorange', alpha=0.7, edgecolor='black', label='Count')
ax.set_title('Histogram: Gaussian Sample', fontsize=14)
ax.set_xlabel('Bins', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.legend(loc='upper right')
ax.grid(axis='y', linestyle='--', alpha=0.7)
fig.savefig('matplotlib_histogram.png')
plt.close(fig)
print("4. Saved matplotlib_histogram.png")

fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(
    segment_shares,
    labels=segment_names,
    colors=segment_palette,
    autopct='%1.1f%%',
    startangle=140,
    explode=(0.1, 0, 0, 0, 0),
    shadow=True
)
ax.set_title('Market Share Breakdown', fontsize=14)
ax.legend(segment_names, title="Items", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
fig.tight_layout()
fig.savefig('matplotlib_pie_chart.png')
plt.close(fig)
print("5. Saved matplotlib_pie_chart.png")

dashboard, axes = plt.subplots(2, 3, figsize=(15, 10))
dashboard.suptitle('Combined Matplotlib Dashboard', fontsize=16)

axes[0, 0].plot(t_vals, wave_sin, color='navy', label='Sin(t)')
axes[0, 0].set_title('Sine Wave')
axes[0, 0].set_xlabel('t')
axes[0, 0].set_ylabel('Amplitude')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].bar(groups, scores, color='slateblue')
axes[0, 1].set_title('Group Scores')
axes[0, 1].set_xlabel('Groups')
axes[0, 1].set_ylabel('Score')
axes[0, 1].tick_params(axis='x', rotation=30)

axes[0, 2].scatter(pts_x, pts_y, s=30, color='darkcyan', label='Samples')
axes[0, 2].set_title('Scatter View')
axes[0, 2].set_xlabel('X')
axes[0, 2].set_ylabel('Y')
axes[0, 2].legend()
axes[0, 2].grid(True)

axes[1, 0].hist(dist_sample, bins=20, color='darkorange', alpha=0.75)
axes[1, 0].set_title('Distribution')
axes[1, 0].set_xlabel('Value')
axes[1, 0].set_ylabel('Count')

axes[1, 1].pie(segment_shares, labels=segment_names, colors=segment_palette, autopct='%1.0f%%', startangle=90)
axes[1, 1].set_title('Share Breakdown')

axes[1, 2].plot(t_vals, wave_cos, color='crimson', label='Cos(t)')
axes[1, 2].set_title('Cosine Wave')
axes[1, 2].set_xlabel('t')
axes[1, 2].set_ylabel('Cos(t)')
axes[1, 2].legend()
axes[1, 2].grid(True)

dashboard.tight_layout()
dashboard.savefig('matplotlib_subplots.png')
plt.close(dashboard)
print("6. Saved matplotlib_subplots.png")

print("\nAll Matplotlib charts generated.")
