# Movie Rating Classifier - Decision Tree vs KNN
# Predict movie rating category from metadata

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv('/kaggle/input/the-movies-dataset/movies_metadata.csv', low_memory=False)

print("=" * 80)
print("MOVIE RATING CLASSIFIER - Decision Tree vs KNN")
print("=" * 80)

# 1. DATA CLEANING
print("\n[1] DATA CLEANING")
print(f"Initial shape: {df.shape}")

# Remove duplicates
df = df.drop_duplicates()
print(f"After removing duplicates: {df.shape}")

# Select relevant columns
relevant_cols = ['budget', 'revenue', 'runtime', 'vote_average', 'vote_count', 'popularity']
df_clean = df[relevant_cols].copy()

# Remove rows with missing vote_average
df_clean = df_clean.dropna(subset=['vote_average'])

# Convert to numeric and fill missing values
df_clean['budget'] = pd.to_numeric(df_clean['budget'], errors='coerce').fillna(0)
df_clean['revenue'] = pd.to_numeric(df_clean['revenue'], errors='coerce').fillna(0)
df_clean['runtime'] = pd.to_numeric(df_clean['runtime'], errors='coerce').fillna(0)
df_clean['vote_count'] = pd.to_numeric(df_clean['vote_count'], errors='coerce').fillna(0)
df_clean['popularity'] = pd.to_numeric(df_clean['popularity'], errors='coerce').fillna(0)

# Remove rows with all zeros in budget/revenue
df_clean = df_clean[(df_clean['budget'] > 0) | (df_clean['revenue'] > 0)]

print(f"After cleaning: {df_clean.shape}")
print(f"\nMissing values after cleaning:\n{df_clean.isnull().sum()}")

# 2. CREATE TARGET VARIABLE
print("\n[2] CREATE TARGET CLASSES")
def categorize_rating(vote_avg):
    if vote_avg < 5:
        return 'Faible'
    elif 5 <= vote_avg < 7:
        return 'Moyenne'
    else:
        return 'Élevée'

df_clean['rating_category'] = df_clean['vote_average'].apply(categorize_rating)

print("Rating distribution:")
distribution = df_clean['rating_category'].value_counts()
print(distribution)
print(f"\nPercentages:\n{(distribution / len(df_clean) * 100).round(2)}")

# 3. PREPARE DATA
print("\n[3] PREPARE FEATURES & TARGET")
X = df_clean[['budget', 'revenue', 'runtime', 'vote_count', 'popularity']]
y = df_clean['rating_category']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale features (important for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. DECISION TREE CLASSIFIER
print("\n" + "=" * 80)
print("MODEL 1: DECISION TREE CLASSIFIER")
print("=" * 80)

dt = DecisionTreeClassifier(max_depth=10, random_state=42, min_samples_split=5)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)

dt_accuracy = accuracy_score(y_test, y_pred_dt)
dt_precision = precision_score(y_test, y_pred_dt, average='weighted')
dt_recall = recall_score(y_test, y_pred_dt, average='weighted')
dt_f1 = f1_score(y_test, y_pred_dt, average='weighted')

print(f"\nAccuracy:  {dt_accuracy:.4f}")
print(f"Precision: {dt_precision:.4f}")
print(f"Recall:    {dt_recall:.4f}")
print(f"F1-Score:  {dt_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

print("Confusion Matrix:")
cm_dt = confusion_matrix(y_test, y_pred_dt)
print(cm_dt)

# 5. K-NEAREST NEIGHBORS (KNN)
print("\n" + "=" * 80)
print("MODEL 2: K-NEAREST NEIGHBORS (KNN, k=5)")
print("=" * 80)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

knn_accuracy = accuracy_score(y_test, y_pred_knn)
knn_precision = precision_score(y_test, y_pred_knn, average='weighted')
knn_recall = recall_score(y_test, y_pred_knn, average='weighted')
knn_f1 = f1_score(y_test, y_pred_knn, average='weighted')

print(f"\nAccuracy:  {knn_accuracy:.4f}")
print(f"Precision: {knn_precision:.4f}")
print(f"Recall:    {knn_recall:.4f}")
print(f"F1-Score:  {knn_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))

print("Confusion Matrix:")
cm_knn = confusion_matrix(y_test, y_pred_knn)
print(cm_knn)

# 6. MODEL COMPARISON
print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

comparison_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Decision Tree': [dt_accuracy, dt_precision, dt_recall, dt_f1],
    'KNN': [knn_accuracy, knn_precision, knn_recall, knn_f1]
})

print("\n", comparison_df.round(4))

print(f"\n🏆 Better Model: {'Decision Tree' if dt_accuracy > knn_accuracy else 'KNN'}")
print(f"Accuracy Difference: {abs(dt_accuracy - knn_accuracy):.4f}")

# 7. FEATURE IMPORTANCE
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE (Decision Tree)")
print("=" * 80)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n", feature_importance.round(4))

# 8. VISUALIZATIONS
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Confusion Matrix - Decision Tree
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=['Faible', 'Moyenne', 'Élevée'],
            yticklabels=['Faible', 'Moyenne', 'Élevée'])
axes[0, 0].set_title('Decision Tree - Confusion Matrix')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_xlabel('Predicted')

# Confusion Matrix - KNN
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1],
            xticklabels=['Faible', 'Moyenne', 'Élevée'],
            yticklabels=['Faible', 'Moyenne', 'Élevée'])
axes[0, 1].set_title('KNN - Confusion Matrix')
axes[0, 1].set_ylabel('Actual')
axes[0, 1].set_xlabel('Predicted')

# Model Comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.35

axes[1, 0].bar(x - width/2, [dt_accuracy, dt_precision, dt_recall, dt_f1], width, label='Decision Tree')
axes[1, 0].bar(x + width/2, [knn_accuracy, knn_precision, knn_recall, knn_f1], width, label='KNN')
axes[1, 0].set_ylabel('Score')
axes[1, 0].set_title('Model Performance Comparison')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(metrics)
axes[1, 0].legend()
axes[1, 0].set_ylim([0, 1])
axes[1, 0].grid(axis='y', alpha=0.3)

# Feature Importance
axes[1, 1].barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
axes[1, 1].set_xlabel('Importance')
axes[1, 1].set_title('Feature Importance (Decision Tree)')
axes[1, 1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "=" * 80)
print("✅ ANALYSIS COMPLETE!")
print("=" * 80)
