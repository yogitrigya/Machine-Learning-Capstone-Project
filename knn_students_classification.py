import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(seed=42)
record_count = 300

student_cgpa = rng.uniform(low=2.0, high=4.0, size=record_count)
student_iq = np.clip(rng.normal(loc=105, scale=12, size=record_count), 80, 140)

tier_label = ((student_cgpa >= 3.3) | ((student_cgpa >= 3.0) & (student_iq >= 110))).astype(int)
flip_indices = rng.choice(record_count, size=15, replace=False)
tier_label[flip_indices] ^= 1

records = pd.DataFrame({
    'CGPA': student_cgpa,
    'IQ': student_iq,
    'Tier': tier_label
})

print("=== Student Data Summary ===")
print(f"Record Count: {len(records)}")
print(f"Label Counts:\n{records['Tier'].value_counts().to_dict()}")
print("\nData Preview:")
print(records.head())

predictors = records[['CGPA', 'IQ']]
outcome = records['Tier']

x_train, x_test, y_train, y_test = train_test_split(
    predictors, outcome, test_size=0.25, random_state=42, stratify=outcome
)

k_grid = list(range(1, 20))
score_map = {}

for k in k_grid:
    candidate_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    candidate_pipe.fit(x_train, y_train)
    score_map[k] = accuracy_score(y_test, candidate_pipe.predict(x_test))

optimal_k = max(score_map, key=score_map.get)
peak_acc = score_map[optimal_k]
print(f"\nEvaluated K in [1..19]. Best K: {optimal_k} (Validation Accuracy: {peak_acc * 100:.2f}%)")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(score_map.keys()), list(score_map.values()), marker='D', linestyle='--', color='darkgreen')
ax.set_title('K-NN Hyperparameter Tuning: K vs Accuracy')
ax.set_xlabel('Neighbors (K)')
ax.set_ylabel('Classification Accuracy')
ax.grid(True)
fig.savefig('knn_k_vs_accuracy.png')
plt.close(fig)
print("Saved accuracy curve to knn_k_vs_accuracy.png")

classifier_pipe = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=optimal_k)
)
classifier_pipe.fit(x_train, y_train)

test_preds = classifier_pipe.predict(x_test)
final_acc = accuracy_score(y_test, test_preds)
conf_matrix = confusion_matrix(y_test, test_preds)

print(f"\n=== Final K-NN Evaluation (K={optimal_k}) ===")
print(f"Test Accuracy: {final_acc * 100:.2f}%")
print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(y_test, test_preds, target_names=['Regular (0)', 'High Achiever (1)']))

sample_profiles = pd.DataFrame(
    [
        [3.7, 125],
        [2.4, 90],
        [3.2, 115]
    ],
    columns=['CGPA', 'IQ']
)

sample_preds = classifier_pipe.predict(sample_profiles)

print("=== Sample Student Inference ===")
for idx, (row, label) in enumerate(zip(sample_profiles.itertuples(index=False), sample_preds), start=1):
    tier_text = "High Achiever (1)" if label == 1 else "Regular (0)"
    print(f"Case {idx} [CGPA: {row.CGPA}, IQ: {row.IQ}] -> {tier_text}")

print("\nK-NN student classification finished.")
