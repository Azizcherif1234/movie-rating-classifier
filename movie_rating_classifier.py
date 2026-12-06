import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('movies_metadata.csv', low_memory=False)

print("=" * 80)
print("MOVIE RATING CLASSIFIER - Decision Tree vs KNN")
print("=" * 80)

# 1. DATA CLEANING
print("\n[1] DATA CLEANING")
print(f"Initial shape: {df.shape}")

# Remove duplicates
df = df.drop_duplicates()
print(f"After removing duplicates: {df.shape}")

# Handle missing values
print("\nMissing values:")
print(df.isnull().sum().head(10))

# Select relevant columns
relevant_cols = ['budget', 'revenue', 'runtime', 'vote_average', 'vote_count', 'popularity']
df_clean = df[relevant_cols].copy()

# Remove rows with missing vote_average
df_clean = df_clean.dropna(subset=['vote_average'])

# Fill other missing values
df_clean['budget'] = pd.to_numeric(df_clean['budget'], errors='coerce').fillna(0)
df_clean['revenue'] = pd.to_numeric(df_clean['revenue'], errors='coerce').fillna(0)
df_clean['runtime'] = pd.to_numeric(df_clean['runtime'], errors='coerce').fillna(0)
df_clean['vote_count'] = pd.to_numeric(df_clean['vote_count'], errors='coerce').fillna(0)
df_clean['popularity'] = pd.to_numeric(df_clean['popularity'], errors='coerce').fillna(0)

# Remove rows with all zeros in budget/revenue
df_clean = df_clean[(df_clean['budget'] > 0) | (df_clean['revenue'] > 0)]

print(f"After cleaning: {df_clean.shape}")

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
print(df_clean['rating_category'].value_counts())
print()

# 3. PREPARE DATA
print("[3] PREPARE FEATURES & TARGET")
X = df_clean[['budget', 'revenue', 'runtime', 'vote_count', 'popularity']]
y = df_clean['rating_category']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. DECISION TREE
print("\n" + "=" * 80)
print("DECISION TREE CLASSIFIER")
print("=" * 80)

dt = DecisionTreeClassifier(max_depth=10, random_state=42, min_samples_split=5)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred_dt), 4))
print("Precision:", round(precision_score(y_test, y_pred_dt, average='weighted'), 4))
print("Recall:", round(recall_score(y_test, y_pred_dt, average='weighted'), 4))
print("F1-Score:", round(f1_score(y_test, y_pred_dt, average='weighted'), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))

# 5. KNN
print("\n" + "=" * 80)
print("K-NEAREST NEIGHBORS (KNN)")
print("=" * 80)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred_knn), 4))
print("Precision:", round(precision_score(y_test, y_pred_knn, average='weighted'), 4))
print("Recall:", round(recall_score(y_test, y_pred_knn, average='weighted'), 4))
print("F1-Score:", round(f1_score(y_test, y_pred_knn, average='weighted'), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_knn))

# 6. COMPARISON
print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

dt_acc = accuracy_score(y_test, y_pred_dt)
knn_acc = accuracy_score(y_test, y_pred_knn)

print(f"\nDecision Tree Accuracy: {round(dt_acc, 4)}")
print(f"KNN Accuracy: {round(knn_acc, 4)}")
print(f"\nBetter model: {'Decision Tree' if dt_acc > knn_acc else 'KNN'}")
print(f"Accuracy difference: {round(abs(dt_acc - knn_acc), 4)}")

# 7. FEATURE IMPORTANCE (Decision Tree)
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE (Decision Tree)")
print("=" * 80)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': dt.feature_importances_
}).sort_values('importance', ascending=False)

print("\n", feature_importance)

print("\n" + "=" * 80)
print("DONE!")
print("=" * 80)
