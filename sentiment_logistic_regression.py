import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

pos_corpus = [
    "This product is amazing! I love it so much.",
    "Excellent quality, highly recommend to everyone.",
    "Great customer service and fast delivery.",
    "Best purchase I have made this year! Super happy.",
    "Really good performance and top notch design.",
    "Fantastic experience! Will buy again for sure.",
    "Works perfectly, very satisfied with this item.",
    "Awesome features and very easy to use.",
    "Loved the packaging and overall build quality.",
    "Five stars! Exceeded my expectations.",
    "Decent value for money, satisfied overall.",
    "Impressive speed and reliable functionality.",
    "Wonderful experience, super friendly user interface.",
    "Highly impressive product, works like a charm.",
    "Very nice! Exactly what I was looking for.",
    "Perfect quality, could not ask for anything better.",
    "Outstanding performance, worth every penny.",
    "Super happy with my purchase, highly recommended.",
    "Excellent build quality, very durable and strong.",
    "Amazing value, great product for the price.",
    "Fantastic product, everything works flawlessly.",
    "Very pleased with this item, excellent choice.",
    "Top quality product, exceeds expectations easily.",
    "Great product, fast shipping and well packaged.",
    "Love this product, works perfectly as described.",
    "Excellent buy, great quality and fast delivery.",
    "Superb quality, exactly what I needed and wanted.",
    "Perfect! No complaints at all, highly satisfied.",
    "Wonderful quality, very happy with this purchase.",
    "Excellent product, will definitely buy again soon."
]

neg_corpus = [
    "Terrible product, broke down on the first day.",
    "Completely disappointed. Waste of money.",
    "Horrible quality, do not buy this item.",
    "Very slow performance and poor customer support.",
    "Item arrived damaged and unusable.",
    "Bad experience, failed to meet any expectation.",
    "Worst purchase ever! Extremely frustrating.",
    "Defective item, returned it immediately.",
    "Useless product, does not work as advertised.",
    "Cheap materials, broke easily within a week.",
    "Poor design and very hard to setup.",
    "Regret buying this, zero customer service.",
    "Not good at all, total failure.",
    "Very unsatisfied, bad build quality and slow.",
    "Extremely disappointed with this garbage product.",
    "Absolutely terrible, do not waste your money.",
    "Completely broken out of the box, useless.",
    "Poor quality control, item defective on arrival.",
    "Waste of money, stopped working after one day.",
    "Horrible experience, product is completely flawed.",
    "Bad construction, pieces missing and broken.",
    "Extremely poor quality, feels very cheaply made.",
    "Terrible customer service, refused to help me.",
    "Useless and broken, complete disappointment.",
    "Very poor design, difficult to use and unreliable.",
    "Complete garbage, save your money and avoid.",
    "Disappointing product, nothing works as intended.",
    "Low quality materials, broke within hours of use.",
    "Awful experience, product arrived broken and useless.",
    "Terrible value, overpriced for such poor quality."
]

labeled_rows = [(text, 1) for text in pos_corpus] + [(text, 0) for text in neg_corpus]
corpus_df = pd.DataFrame(labeled_rows, columns=['text', 'label'])

print("=== Sentiment Corpus Summary ===")
print(f"Total Reviews: {corpus_df.shape[0]}")
print(f"Positive Reviews: {(corpus_df['label'] == 1).sum()}")
print(f"Negative Reviews: {(corpus_df['label'] == 0).sum()}")
print("\nSample Records:")
print(corpus_df.head())

x_train, x_test, y_train, y_test = train_test_split(
    corpus_df['text'],
    corpus_df['label'],
    test_size=0.2,
    random_state=42,
    stratify=corpus_df['label']
)

text_classifier = make_pipeline(
    TfidfVectorizer(lowercase=True, stop_words='english', max_features=500),
    LogisticRegression(random_state=42, max_iter=1000)
)
text_classifier.fit(x_train, y_train)

predictions = text_classifier.predict(x_test)
score = accuracy_score(y_test, predictions)
matrix = confusion_matrix(y_test, predictions)

print("\n=== Evaluation Results ===")
print(f"Test Accuracy: {score * 100:.2f}%")
print("\nConfusion Matrix:")
print(pd.DataFrame(matrix, index=['Actual Neg', 'Actual Pos'], columns=['Pred Neg', 'Pred Pos']))

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=['Negative', 'Positive']))

test_phrases = [
    "This is the best gadget ever, totally worth it!",
    "Awful product, broke in two minutes and stopped working.",
    "Excellent quality and great customer service!",
    "Horrible experience, completely waste of money.",
    "Really good value for the price, recommended."
]
phrase_preds = text_classifier.predict(test_phrases)

print("\n=== Unseen Review Inference ===")
for phrase, outcome in zip(test_phrases, phrase_preds):
    sentiment_tag = "Positive" if outcome == 1 else "Negative"
    print(f"Input: \"{phrase}\" -> {sentiment_tag}")

print("\nSentiment classification task completed.")
