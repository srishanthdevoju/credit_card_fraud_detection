"""
Credit Card Fraud Detection - Model Training Script
Trains Logistic Regression, Random Forest, Isolation Forest and performs PCA Analysis.
Saves all models to the models/ folder.
"""

import pandas as pd
import numpy as np
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, precision_recall_curve, roc_curve)
from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load Data ──
print("=" * 60)
print("1. LOADING DATASET")
print("=" * 60)
df = pd.read_csv('creditcard.csv')
print(f"Shape: {df.shape}")
print(f"\nClass Distribution:")
print(df['Class'].value_counts())
print(f"\nFraud Percentage: {df['Class'].mean()*100:.4f}%")
print(f"Missing Values: {df.isnull().sum().sum()}")

# ── 2. EDA & Visualization ──
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)

# Class distribution plot
fig, ax = plt.subplots(figsize=(6, 4))
colors = ['#2ecc71', '#e74c3c']
df['Class'].value_counts().plot(kind='bar', color=colors, ax=ax)
ax.set_title('Class Distribution (Highly Imbalanced)')
ax.set_xticklabels(['Non-Fraud (0)', 'Fraud (1)'], rotation=0)
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig('plots/class_distribution.png', dpi=150)
plt.close()

# Amount distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df[df['Class']==0]['Amount'].hist(bins=50, ax=axes[0], color='#2ecc71', alpha=0.7)
axes[0].set_title('Non-Fraud Transaction Amounts')
axes[0].set_xlabel('Amount')
df[df['Class']==1]['Amount'].hist(bins=50, ax=axes[1], color='#e74c3c', alpha=0.7)
axes[1].set_title('Fraud Transaction Amounts')
axes[1].set_xlabel('Amount')
plt.tight_layout()
plt.savefig('plots/amount_distribution.png', dpi=150)
plt.close()

# Correlation heatmap (top features)
fig, ax = plt.subplots(figsize=(10, 8))
corr_with_class = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
top_features = corr_with_class.head(10).index.tolist()
top_features.append('Class')
sns.heatmap(df[top_features].corr(), annot=True, cmap='RdBu_r', center=0, ax=ax, fmt='.2f')
ax.set_title('Correlation Heatmap - Top Features')
plt.tight_layout()
plt.savefig('plots/correlation_heatmap.png', dpi=150)
plt.close()

print("EDA plots saved to plots/ folder.")
print(f"Top correlated features with fraud: {corr_with_class.head(5).index.tolist()}")

# ── 3. Preprocessing ──
print("\n" + "=" * 60)
print("3. DATA PREPROCESSING")
print("=" * 60)

scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled'] = scaler.fit_transform(df[['Time']])

# Save the scaler
amount_scaler = StandardScaler()
amount_scaler.fit(df[['Amount']])
joblib.dump(amount_scaler, 'models/amount_scaler.pkl')

time_scaler = StandardScaler()
time_scaler.fit(df[['Time']])
joblib.dump(time_scaler, 'models/time_scaler.pkl')

X = df.drop(['Class', 'Amount', 'Time'], axis=1)
y = df['Class']

feature_names = X.columns.tolist()
joblib.dump(feature_names, 'models/feature_names.pkl')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train fraud ratio: {y_train.mean()*100:.4f}%")

# Apply SMOTE for supervised models
print("\nApplying SMOTE to handle class imbalance...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"After SMOTE - Train set: {X_train_smote.shape}")
print(f"After SMOTE - Class distribution: {pd.Series(y_train_smote).value_counts().to_dict()}")

# ── 4. Logistic Regression ──
print("\n" + "=" * 60)
print("4. LOGISTIC REGRESSION")
print("=" * 60)

lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
lr.fit(X_train_smote, y_train_smote)
y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, target_names=['Non-Fraud', 'Fraud']))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob_lr):.4f}")
print(f"Precision (Fraud): {precision_score(y_test, y_pred_lr):.4f}")
print(f"Recall (Fraud): {recall_score(y_test, y_pred_lr):.4f}")
print(f"F1 (Fraud): {f1_score(y_test, y_pred_lr):.4f}")

joblib.dump(lr, 'models/logistic_regression.pkl')
print("Model saved: models/logistic_regression.pkl")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
ax.set_title('Logistic Regression - Confusion Matrix')
ax.set_ylabel('Actual')
ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('plots/lr_confusion_matrix.png', dpi=150)
plt.close()

# ── 5. Random Forest ──
print("\n" + "=" * 60)
print("5. RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=15)
rf.fit(X_train_smote, y_train_smote)
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=['Non-Fraud', 'Fraud']))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob_rf):.4f}")
print(f"Precision (Fraud): {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall (Fraud): {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1 (Fraud): {f1_score(y_test, y_pred_rf):.4f}")

joblib.dump(rf, 'models/random_forest.pkl')
print("Model saved: models/random_forest.pkl")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
ax.set_title('Random Forest - Confusion Matrix')
ax.set_ylabel('Actual')
ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('plots/rf_confusion_matrix.png', dpi=150)
plt.close()

# Feature Importance
feat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 6))
feat_imp.head(15).plot(kind='barh', color='#27ae60', ax=ax)
ax.set_title('Random Forest - Top 15 Feature Importances')
ax.set_xlabel('Importance')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('plots/rf_feature_importance.png', dpi=150)
plt.close()

# ── 6. Isolation Forest (Anomaly Detection) ──
print("\n" + "=" * 60)
print("6. ISOLATION FOREST (Anomaly Detection)")
print("=" * 60)

iso_forest = IsolationForest(n_estimators=100, contamination=0.00173, random_state=42, n_jobs=-1)
iso_forest.fit(X_train)
y_pred_iso = iso_forest.predict(X_test)
y_pred_iso_binary = np.where(y_pred_iso == -1, 1, 0)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_iso_binary, target_names=['Non-Fraud', 'Fraud']))
print(f"Precision (Fraud): {precision_score(y_test, y_pred_iso_binary):.4f}")
print(f"Recall (Fraud): {recall_score(y_test, y_pred_iso_binary):.4f}")
print(f"F1 (Fraud): {f1_score(y_test, y_pred_iso_binary):.4f}")

joblib.dump(iso_forest, 'models/isolation_forest.pkl')
print("Model saved: models/isolation_forest.pkl")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_iso_binary)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax,
            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
ax.set_title('Isolation Forest - Confusion Matrix')
ax.set_ylabel('Actual')
ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('plots/iso_confusion_matrix.png', dpi=150)
plt.close()

# ── 7. PCA Analysis ──
print("\n" + "=" * 60)
print("7. PCA ANALYSIS")
print("=" * 60)
print("Note: V1-V28 are already PCA-transformed features from the original dataset.")

pca_full = PCA()
X_all = df.drop(['Class', 'Amount', 'Time'], axis=1)
pca_full.fit(X_all)

explained_var = pca_full.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)
print(f"\nTotal components: {len(explained_var)}")
print(f"Variance explained by first 10 components: {cumulative_var[9]*100:.2f}%")
print(f"Variance explained by first 20 components: {cumulative_var[19]*100:.2f}%")
n_95 = np.argmax(cumulative_var >= 0.95) + 1
print(f"Components needed for 95% variance: {n_95}")

joblib.dump(pca_full, 'models/pca_model.pkl')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, len(explained_var)+1), explained_var, color='#3498db', alpha=0.7)
axes[0].set_title('PCA - Individual Explained Variance')
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Variance Ratio')

axes[1].plot(range(1, len(cumulative_var)+1), cumulative_var, 'r-o', markersize=3)
axes[1].axhline(y=0.95, color='k', linestyle='--', label='95% threshold')
axes[1].set_title('PCA - Cumulative Explained Variance')
axes[1].set_xlabel('Number of Components')
axes[1].set_ylabel('Cumulative Variance Ratio')
axes[1].legend()
plt.tight_layout()
plt.savefig('plots/pca_analysis.png', dpi=150)
plt.close()

# PCA 2D visualization
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_all)
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=df['Class'], cmap='RdYlGn_r', alpha=0.3, s=1)
ax.set_title('PCA 2D Projection - Fraud vs Non-Fraud')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
plt.colorbar(scatter, label='Class (0=Non-Fraud, 1=Fraud)')
plt.tight_layout()
plt.savefig('plots/pca_2d_scatter.png', dpi=150)
plt.close()

# ── 8. Model Comparison ──
print("\n" + "=" * 60)
print("8. MODEL COMPARISON")
print("=" * 60)

results = {
    'Model': ['Logistic Regression', 'Random Forest', 'Isolation Forest'],
    'Precision': [precision_score(y_test, y_pred_lr),
                  precision_score(y_test, y_pred_rf),
                  precision_score(y_test, y_pred_iso_binary)],
    'Recall': [recall_score(y_test, y_pred_lr),
               recall_score(y_test, y_pred_rf),
               recall_score(y_test, y_pred_iso_binary)],
    'F1-Score': [f1_score(y_test, y_pred_lr),
                 f1_score(y_test, y_pred_rf),
                 f1_score(y_test, y_pred_iso_binary)]
}

results_df = pd.DataFrame(results)
results_df.to_csv('models/model_comparison.csv', index=False)
print(results_df.to_string(index=False))

# ROC Curves (LR & RF only)
fig, ax = plt.subplots(figsize=(8, 6))
for name, y_prob in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf)]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.4f})')
ax.plot([0,1],[0,1], 'k--', alpha=0.5)
ax.set_title('ROC Curve Comparison')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend()
plt.tight_layout()
plt.savefig('plots/roc_comparison.png', dpi=150)
plt.close()

# Precision-Recall Curves
fig, ax = plt.subplots(figsize=(8, 6))
for name, y_prob in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf)]:
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ax.plot(rec, prec, label=name)
ax.set_title('Precision-Recall Curve Comparison')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.legend()
plt.tight_layout()
plt.savefig('plots/precision_recall_comparison.png', dpi=150)
plt.close()

# Bar chart comparison
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(results['Model']))
w = 0.25
ax.bar(x - w, results['Precision'], w, label='Precision', color='#3498db')
ax.bar(x, results['Recall'], w, label='Recall', color='#e74c3c')
ax.bar(x + w, results['F1-Score'], w, label='F1-Score', color='#2ecc71')
ax.set_xticks(x)
ax.set_xticklabels(results['Model'])
ax.set_title('Model Comparison - Fraud Detection Metrics')
ax.set_ylabel('Score')
ax.legend()
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig('plots/model_comparison.png', dpi=150)
plt.close()

print("\n" + "=" * 60)
print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("=" * 60)
print(f"\nModels saved in: models/")
print(f"Plots saved in: plots/")
for f in os.listdir('models'):
    print(f"  - {f}")
