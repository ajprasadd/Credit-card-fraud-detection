🕵️ Credit Card Fraud Detection

This project builds a Machine Learning pipeline to detect fraudulent transactions using the Kaggle Credit Card Fraud Dataset
. It handles imbalanced data with SMOTE, trains multiple models, tunes thresholds, and outputs performance metrics, visualizations, and predictions.

📂 Dataset
Source: Kaggle – Credit Card Fraud Detection
Rows: 284,807
Frauds:492 (0.172%)
Columns:
Time → Seconds since first transaction
V1–V28 → PCA-transformed features (original features anonymized)
Amount → Transaction amount
Class → Target (0 = Legitimate, 1 = Fraud)
⚠️ Note: V1–28 are anonymized PCA features, not directly interpretable.

🛠️ Tech Stack
Python 3.8+
Libraries:
Data: pandas, numpy
ML: scikit-learn, imbalanced-learn

Visualization: matplotlib, seaborn
🚀 Project Workflo
1. Data Preprocessing
Handle imbalance with SMOTE (oversampling minority class).
Scale features using StandardScaler.
Stratified train-test split.

2. Model Training
Models: Logistic Regression & Random Forest
Cross-validation on PR AUC (Average Precision)
Best model saved as model.pkl

3. Threshold Tuning
Default threshold = 0.5
Tune decision threshold using F2-score (favoring recall).
Save tuned threshold in threshold.txt

4. Evaluation Metrics
Accuracy (not reliable due to imbalance)
Precision, Recall, F1, F2
ROC AUC & PR AUC
Confusion Matrices (Default vs Tuned thresholds)

5. Outputs
 scores for all metrics
true labels, fraud probability, predictions
 ROC curve
 Precision-Recall curve
 confusion matrices
model.pkl – trained model
tuned decision threshold
