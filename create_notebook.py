import json

cells = []

def md(source):
    cells.append({"cell_type":"markdown","metadata":{},"source":[source]})

def code(source):
    cells.append({"cell_type":"code","metadata":{},"source":[source],"outputs":[],"execution_count":None})

md("# 🛡️ Credit Card Fraud Detection\n\n## Algorithms: Logistic Regression | Random Forest | Isolation Forest | PCA Analysis\n\n### Learning Objectives:\n- Handling **imbalanced datasets** (0.17% fraud)\n- **Precision/Recall** tradeoffs in fraud detection\n- Real-world **banking AI** application\n- **Anomaly detection** with Isolation Forest\n- **PCA** dimensionality analysis")

code("# Install dependencies\n!pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn joblib -q")

code("import pandas as pd\nimport numpy as np\nimport os\nimport joblib\nimport warnings\nwarnings.filterwarnings('ignore')\n\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier, IsolationForest\nfrom sklearn.decomposition import PCA\nfrom sklearn.metrics import (classification_report, confusion_matrix,\n                             precision_score, recall_score, f1_score,\n                             roc_auc_score, precision_recall_curve, roc_curve)\nfrom imblearn.over_sampling import SMOTE\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n%matplotlib inline\nplt.style.use('seaborn-v0_8-darkgrid')\nprint('Libraries loaded successfully!')")

md("## 1. Load & Explore Dataset")

code("df = pd.read_csv('creditcard.csv')\nprint(f'Shape: {df.shape}')\nprint(f'\\nFirst 5 rows:')\ndf.head()")

code("print('Dataset Info:')\nprint(f'Columns: {df.columns.tolist()}')\nprint(f'\\nMissing values: {df.isnull().sum().sum()}')\nprint(f'\\nClass Distribution:')\nprint(df['Class'].value_counts())\nprint(f'\\nFraud Percentage: {df[\"Class\"].mean()*100:.4f}%')")

code("df.describe()")

md("## 2. Exploratory Data Analysis (EDA)")

code("# Class Distribution - Highly Imbalanced!\nfig, axes = plt.subplots(1, 2, figsize=(12, 4))\ncolors = ['#2ecc71', '#e74c3c']\ndf['Class'].value_counts().plot(kind='bar', color=colors, ax=axes[0])\naxes[0].set_title('Class Distribution (Count)', fontsize=14, fontweight='bold')\naxes[0].set_xticklabels(['Non-Fraud', 'Fraud'], rotation=0)\naxes[0].set_ylabel('Count')\n\ndf['Class'].value_counts(normalize=True).plot(kind='pie', colors=colors, \n    autopct='%1.3f%%', ax=axes[1], labels=['Non-Fraud', 'Fraud'])\naxes[1].set_title('Class Distribution (%)', fontsize=14, fontweight='bold')\nplt.tight_layout()\nplt.show()")

code("# Transaction Amount Distribution\nfig, axes = plt.subplots(1, 2, figsize=(14, 5))\ndf[df['Class']==0]['Amount'].hist(bins=50, ax=axes[0], color='#2ecc71', alpha=0.7, edgecolor='black')\naxes[0].set_title('Non-Fraud Transaction Amounts', fontsize=13, fontweight='bold')\naxes[0].set_xlabel('Amount ($)')\ndf[df['Class']==1]['Amount'].hist(bins=50, ax=axes[1], color='#e74c3c', alpha=0.7, edgecolor='black')\naxes[1].set_title('Fraud Transaction Amounts', fontsize=13, fontweight='bold')\naxes[1].set_xlabel('Amount ($)')\nplt.tight_layout()\nplt.show()\n\nprint(f'Non-Fraud - Mean: ${df[df[\"Class\"]==0][\"Amount\"].mean():.2f}, Max: ${df[df[\"Class\"]==0][\"Amount\"].max():.2f}')\nprint(f'Fraud     - Mean: ${df[df[\"Class\"]==1][\"Amount\"].mean():.2f}, Max: ${df[df[\"Class\"]==1][\"Amount\"].max():.2f}')")

code("# Correlation Heatmap - Top Features\ncorr_with_class = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)\ntop_features = corr_with_class.head(10).index.tolist() + ['Class']\n\nfig, ax = plt.subplots(figsize=(10, 8))\nsns.heatmap(df[top_features].corr(), annot=True, cmap='RdBu_r', center=0, fmt='.2f', ax=ax)\nax.set_title('Correlation Heatmap - Top 10 Features', fontsize=14, fontweight='bold')\nplt.tight_layout()\nplt.show()\n\nprint('\\nTop 5 features correlated with fraud:')\nprint(corr_with_class.head(5))")

md("## 3. Data Preprocessing")

code("# Create models directory\nos.makedirs('models', exist_ok=True)\n\n# Scale Amount and Time\nscaler_amount = StandardScaler()\nscaler_time = StandardScaler()\ndf['Amount_scaled'] = scaler_amount.fit_transform(df[['Amount']])\ndf['Time_scaled'] = scaler_time.fit_transform(df[['Time']])\n\n# Save scalers\njoblib.dump(scaler_amount, 'models/amount_scaler.pkl')\njoblib.dump(scaler_time, 'models/time_scaler.pkl')\n\n# Prepare features\nX = df.drop(['Class', 'Amount', 'Time'], axis=1)\ny = df['Class']\nfeature_names = X.columns.tolist()\njoblib.dump(feature_names, 'models/feature_names.pkl')\n\nprint(f'Features shape: {X.shape}')\nprint(f'Feature names: {feature_names}')")

code("# Train-Test Split\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\nprint(f'Train: {X_train.shape}, Test: {X_test.shape}')\nprint(f'Train fraud: {y_train.sum()} ({y_train.mean()*100:.4f}%)')\nprint(f'Test fraud: {y_test.sum()} ({y_test.mean()*100:.4f}%)')")

code("# Apply SMOTE to handle class imbalance\nsmote = SMOTE(random_state=42)\nX_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)\nprint(f'After SMOTE: {X_train_smote.shape}')\nprint(f'Class distribution after SMOTE:')\nprint(pd.Series(y_train_smote).value_counts())")

md("## 4. Model 1: Logistic Regression\n**Purpose:** Binary classification - Fraud vs Non-Fraud")

code("# Train Logistic Regression\nlr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)\nlr.fit(X_train_smote, y_train_smote)\ny_pred_lr = lr.predict(X_test)\ny_prob_lr = lr.predict_proba(X_test)[:, 1]\n\nprint('=== Logistic Regression Results ===')\nprint(classification_report(y_test, y_pred_lr, target_names=['Non-Fraud', 'Fraud']))\nprint(f'ROC-AUC: {roc_auc_score(y_test, y_prob_lr):.4f}')\n\n# Save model\njoblib.dump(lr, 'models/logistic_regression.pkl')\nprint('\\nModel saved: models/logistic_regression.pkl')")

code("# Confusion Matrix\nfig, ax = plt.subplots(figsize=(6, 5))\ncm = confusion_matrix(y_test, y_pred_lr)\nsns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,\n            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])\nax.set_title('Logistic Regression - Confusion Matrix', fontsize=14, fontweight='bold')\nax.set_ylabel('Actual')\nax.set_xlabel('Predicted')\nplt.tight_layout()\nplt.show()")

md("## 5. Model 2: Random Forest\n**Purpose:** Ensemble-based fraud prediction with feature importance")

code("# Train Random Forest\nrf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=15)\nrf.fit(X_train_smote, y_train_smote)\ny_pred_rf = rf.predict(X_test)\ny_prob_rf = rf.predict_proba(X_test)[:, 1]\n\nprint('=== Random Forest Results ===')\nprint(classification_report(y_test, y_pred_rf, target_names=['Non-Fraud', 'Fraud']))\nprint(f'ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}')\n\njoblib.dump(rf, 'models/random_forest.pkl')\nprint('\\nModel saved: models/random_forest.pkl')")

code("# Confusion Matrix\nfig, ax = plt.subplots(figsize=(6, 5))\ncm = confusion_matrix(y_test, y_pred_rf)\nsns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,\n            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])\nax.set_title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')\nax.set_ylabel('Actual')\nax.set_xlabel('Predicted')\nplt.tight_layout()\nplt.show()")

code("# Feature Importance\nfeat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)\nfig, ax = plt.subplots(figsize=(10, 6))\nfeat_imp.head(15).plot(kind='barh', color='#27ae60', ax=ax, edgecolor='black')\nax.set_title('Random Forest - Top 15 Feature Importances', fontsize=14, fontweight='bold')\nax.set_xlabel('Importance')\nax.invert_yaxis()\nplt.tight_layout()\nplt.show()")

md("## 6. Model 3: Isolation Forest (Anomaly Detection)\n**Purpose:** Unsupervised anomaly detection - identifies outliers as potential fraud")

code("# Train Isolation Forest\niso = IsolationForest(n_estimators=100, contamination=0.00173, random_state=42, n_jobs=-1)\niso.fit(X_train)\ny_pred_iso = iso.predict(X_test)\ny_pred_iso_binary = np.where(y_pred_iso == -1, 1, 0)  # -1 = anomaly = fraud\n\nprint('=== Isolation Forest Results ===')\nprint(classification_report(y_test, y_pred_iso_binary, target_names=['Non-Fraud', 'Fraud']))\n\njoblib.dump(iso, 'models/isolation_forest.pkl')\nprint('\\nModel saved: models/isolation_forest.pkl')")

code("# Confusion Matrix\nfig, ax = plt.subplots(figsize=(6, 5))\ncm = confusion_matrix(y_test, y_pred_iso_binary)\nsns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax,\n            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])\nax.set_title('Isolation Forest - Confusion Matrix', fontsize=14, fontweight='bold')\nax.set_ylabel('Actual')\nax.set_xlabel('Predicted')\nplt.tight_layout()\nplt.show()")

md("## 7. PCA Analysis\n**Note:** V1-V28 are already PCA-transformed features from the original confidential data")

code("# PCA on the existing features\npca = PCA()\nX_all = df.drop(['Class', 'Amount', 'Time'], axis=1)\npca.fit(X_all)\n\nexplained = pca.explained_variance_ratio_\ncumulative = np.cumsum(explained)\nn95 = np.argmax(cumulative >= 0.95) + 1\n\nprint(f'Total components: {len(explained)}')\nprint(f'Components for 95% variance: {n95}')\nprint(f'Top 5 variance: {cumulative[4]*100:.2f}%')\n\njoblib.dump(pca, 'models/pca_model.pkl')\nprint('\\nPCA model saved: models/pca_model.pkl')")

code("# PCA Variance Plots\nfig, axes = plt.subplots(1, 2, figsize=(14, 5))\naxes[0].bar(range(1, len(explained)+1), explained, color='#3498db', alpha=0.8, edgecolor='black')\naxes[0].set_title('Individual Explained Variance', fontsize=14, fontweight='bold')\naxes[0].set_xlabel('Principal Component')\naxes[0].set_ylabel('Variance Ratio')\n\naxes[1].plot(range(1, len(cumulative)+1), cumulative, 'r-o', markersize=4)\naxes[1].axhline(y=0.95, color='k', linestyle='--', label='95% threshold')\naxes[1].set_title('Cumulative Explained Variance', fontsize=14, fontweight='bold')\naxes[1].set_xlabel('Number of Components')\naxes[1].set_ylabel('Cumulative Variance')\naxes[1].legend()\nplt.tight_layout()\nplt.show()")

code("# PCA 2D Visualization\nfrom sklearn.decomposition import PCA as PCA2\npca_2d = PCA2(n_components=2)\nX_pca = pca_2d.fit_transform(X_all)\n\nfig, ax = plt.subplots(figsize=(10, 7))\nscatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Class'], cmap='RdYlGn_r', alpha=0.3, s=1)\nax.set_title('PCA 2D Projection - Fraud vs Non-Fraud', fontsize=14, fontweight='bold')\nax.set_xlabel('PC1')\nax.set_ylabel('PC2')\nplt.colorbar(scatter, label='Class (0=Non-Fraud, 1=Fraud)')\nplt.tight_layout()\nplt.show()")

md("## 8. Model Comparison")

code("# Comparison Table\nresults = pd.DataFrame({\n    'Model': ['Logistic Regression', 'Random Forest', 'Isolation Forest'],\n    'Precision': [precision_score(y_test, y_pred_lr), precision_score(y_test, y_pred_rf), precision_score(y_test, y_pred_iso_binary)],\n    'Recall': [recall_score(y_test, y_pred_lr), recall_score(y_test, y_pred_rf), recall_score(y_test, y_pred_iso_binary)],\n    'F1-Score': [f1_score(y_test, y_pred_lr), f1_score(y_test, y_pred_rf), f1_score(y_test, y_pred_iso_binary)]\n})\nresults.to_csv('models/model_comparison.csv', index=False)\nprint(results.to_string(index=False))")

code("# ROC Curves\nfig, axes = plt.subplots(1, 2, figsize=(14, 5))\nfor name, y_prob in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf)]:\n    fpr, tpr, _ = roc_curve(y_test, y_prob)\n    auc = roc_auc_score(y_test, y_prob)\n    axes[0].plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', linewidth=2)\naxes[0].plot([0,1],[0,1], 'k--', alpha=0.5)\naxes[0].set_title('ROC Curves', fontsize=14, fontweight='bold')\naxes[0].set_xlabel('False Positive Rate')\naxes[0].set_ylabel('True Positive Rate')\naxes[0].legend()\n\n# Precision-Recall Curves\nfor name, y_prob in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf)]:\n    prec, rec, _ = precision_recall_curve(y_test, y_prob)\n    axes[1].plot(rec, prec, label=name, linewidth=2)\naxes[1].set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')\naxes[1].set_xlabel('Recall')\naxes[1].set_ylabel('Precision')\naxes[1].legend()\nplt.tight_layout()\nplt.show()")

code("# Bar Chart Comparison\nfig, ax = plt.subplots(figsize=(10, 5))\nx = np.arange(len(results))\nw = 0.25\nax.bar(x - w, results['Precision'], w, label='Precision', color='#3498db', edgecolor='black')\nax.bar(x, results['Recall'], w, label='Recall', color='#e74c3c', edgecolor='black')\nax.bar(x + w, results['F1-Score'], w, label='F1-Score', color='#2ecc71', edgecolor='black')\nax.set_xticks(x)\nax.set_xticklabels(results['Model'])\nax.set_title('Model Comparison - Fraud Detection Metrics', fontsize=14, fontweight='bold')\nax.set_ylabel('Score')\nax.legend()\nax.set_ylim(0, 1.1)\nplt.tight_layout()\nplt.show()")

md("## 9. Summary\n\n### Models Saved in `models/` folder:\n- `logistic_regression.pkl` - Binary classifier\n- `random_forest.pkl` - Ensemble classifier\n- `isolation_forest.pkl` - Anomaly detector\n- `pca_model.pkl` - PCA analysis\n- `amount_scaler.pkl` & `time_scaler.pkl` - Scalers\n- `feature_names.pkl` - Feature list\n- `model_comparison.csv` - Results\n\n### Key Takeaways:\n1. **Imbalanced Data**: Only 0.17% fraud - SMOTE used to balance training\n2. **Precision vs Recall**: Critical tradeoff in fraud detection\n3. **Random Forest** typically achieves best overall performance\n4. **Isolation Forest** works without labels (unsupervised anomaly detection)\n5. **PCA features** V1-V28 already capture the most important patterns")

code("# Verify all saved models\nprint('Models saved in models/ folder:')\nfor f in sorted(os.listdir('models')):\n    size = os.path.getsize(f'models/{f}') / 1024\n    print(f'  ✅ {f} ({size:.1f} KB)')\nprint('\\n🎉 Training complete! Run: streamlit run app.py')")

nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10.0"}},"cells":cells}

with open('Credit_Card_Fraud_Detection.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook created: Credit_Card_Fraud_Detection.ipynb")
