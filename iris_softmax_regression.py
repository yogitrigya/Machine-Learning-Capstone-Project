import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_iris(as_frame=True)
iris_df = dataset.frame
labels = dataset.target_names

print("=== Iris Dataset Summary ===")
print(f"Row Count: {iris_df.shape[0]}")
print(f"Species Labels: {list(labels)}")
print("\nFirst 5 Rows:")
print(iris_df.head())
print("\nTarget Counts:")
print(iris_df['target'].value_counts().sort_index())

features = iris_df.drop(columns=['target'])
target = iris_df['target']

x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

softmax_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(solver='lbfgs', max_iter=200, random_state=42)
)
softmax_pipeline.fit(x_train, y_train)

predicted_classes = softmax_pipeline.predict(x_test)
model_acc = accuracy_score(y_test, predicted_classes)
conf_mat = confusion_matrix(y_test, predicted_classes)

print("\n=== Performance Metrics ===")
print(f"Test Accuracy: {model_acc * 100:.2f}%")
print("\nConfusion Matrix:")
print(conf_mat)

print("\nDetailed Classification Report:")
print(classification_report(y_test, predicted_classes, target_names=labels))

new_samples = pd.DataFrame(
    [
        [5.1, 3.5, 1.4, 0.2],
        [6.7, 3.0, 5.2, 2.3],
        [5.9, 2.8, 4.8, 1.8]
    ],
    columns=features.columns
)

new_preds = softmax_pipeline.predict(new_samples)
new_probs = softmax_pipeline.predict_proba(new_samples)

print("\n=== New Flower Inference ===")
for idx in range(len(new_samples)):
    row_vals = new_samples.iloc[idx].tolist()
    species_name = labels[new_preds[idx]]
    confidence = new_probs[idx].max() * 100
    print(f"Case {idx + 1} {row_vals} -> {species_name} ({confidence:.2f}% confidence)")

print("\nIris classification task finished.")
