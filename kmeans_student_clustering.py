import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(seed=42)

cohort_specs = [
    (2.7, 0.2, 100, 8),
    (3.6, 0.2, 122, 8),
    (3.1, 0.25, 110, 10),
]

cgpa_segments = [
    np.clip(rng.normal(loc=c_mean, scale=c_std, size=100), 2.0, 4.0)
    for c_mean, c_std, _, _ in cohort_specs
]
iq_segments = [
    np.clip(rng.normal(loc=i_mean, scale=i_std, size=100), 80, 140)
    for _, _, i_mean, i_std in cohort_specs
]

student_records = pd.DataFrame({
    'CGPA': np.concatenate(cgpa_segments),
    'IQ': np.concatenate(iq_segments)
})

print("=== Student Dataset Summary ===")
print(f"Total Records: {student_records.shape[0]}")
print(student_records.head())

normalizer = StandardScaler()
scaled_features = normalizer.fit_transform(student_records[['CGPA', 'IQ']])

k_candidates = list(range(1, 10))
wcss_values = [
    KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled_features).inertia_
    for k in k_candidates
]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_candidates, wcss_values, marker='s', linestyle='--', color='navy')
ax.set_title('Elbow Analysis for Optimal Cluster Count')
ax.set_xlabel('Cluster Count (K)')
ax.set_ylabel('Within-Cluster Sum of Squares (Inertia)')
ax.grid(True)
fig.savefig('kmeans_elbow_curve.png')
plt.close(fig)
print("\nSaved elbow plot to kmeans_elbow_curve.png")

best_k = 3
cluster_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
student_records['Group'] = cluster_model.fit_predict(scaled_features)

raw_centroids = normalizer.inverse_transform(cluster_model.cluster_centers_)

print(f"\n=== K-Means Output (K={best_k}) ===")
print("Centroids (Original Scale):")
for cluster_id, coords in enumerate(raw_centroids):
    print(f"Group {cluster_id}: CGPA = {coords[0]:.2f}, IQ = {coords[1]:.2f}")

print("\nGroup Sizes:")
print(student_records['Group'].value_counts().sort_index())

print("\n=== Cluster Breakdown ===")
for cluster_id, group_df in student_records.groupby('Group'):
    avg_cgpa = group_df['CGPA'].mean()
    avg_iq = group_df['IQ'].mean()
    size = len(group_df)

    if avg_cgpa >= 3.4 and avg_iq >= 115:
        profile = "Top Performers (High academic standing paired with strong cognitive scores)."
    elif avg_cgpa <= 2.9 and avg_iq <= 103:
        profile = "Developing Cohort (Foundational learners who would benefit from extra mentoring)."
    else:
        profile = "Balanced Cohort (Steady academic results and moderate cognitive metrics)."

    print(f"\nGroup {cluster_id} ({size} students):")
    print(f"  Mean CGPA: {avg_cgpa:.2f}")
    print(f"  Mean IQ:   {avg_iq:.2f}")
    print(f"  Profile:   {profile}")

fig, ax = plt.subplots(figsize=(9, 6))
palette = ['teal', 'coral', 'gold']
for cluster_id, group_df in student_records.groupby('Group'):
    ax.scatter(
        group_df['CGPA'],
        group_df['IQ'],
        s=50,
        c=palette[cluster_id],
        label=f'Group {cluster_id}',
        alpha=0.75,
        edgecolors='black'
    )

ax.scatter(
    raw_centroids[:, 0],
    raw_centroids[:, 1],
    s=240,
    c='crimson',
    marker='D',
    label='Cluster Centers',
    edgecolors='black'
)

ax.set_title('Student Segmentation: CGPA vs IQ')
ax.set_xlabel('CGPA')
ax.set_ylabel('IQ')
ax.legend()
ax.grid(True)
fig.savefig('kmeans_student_clusters.png')
plt.close(fig)
print("\nSaved cluster visualization to kmeans_student_clusters.png")

print("\nStudent clustering workflow finished.")
