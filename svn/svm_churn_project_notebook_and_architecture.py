# SVM Churn Prediction - End-to-End Notebook
# Filename: svm_churn_project.ipynb (presented as a python script for the canvas)

# ---
# 1. Overview
# This notebook contains an end-to-end SVM churn prediction pipeline:
# - data loading (placeholder)
# - preprocessing
# - train/val/test split
# - scaling
# - GridSearchCV for C/gamma/kernel
# - evaluation and reports (confusion matrix, classification report, ROC)
# - model saving
# - minimal Flask API for deployment
# - Dockerfile snippet and architecture notes
# - visual explanation (decision boundary plots for high/low gamma and high/low C)

# ---
# 2. Requirements
# pip install pandas numpy scikit-learn matplotlib seaborn joblib flask

# ---
# 3. Code

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, roc_auc_score, roc_curve)
import joblib
import seaborn as sns
sns.set()

# -----------------------
# Helper functions
# -----------------------

def load_data(path="telecom_churn.csv"):
    # Placeholder loader - replace with actual dataset path
    df = pd.read_csv(path)
    return df


def preprocess(df, target_col='Churn'):
    # Basic preprocessing - adapt to your dataset
    df = df.copy()
    # Map Yes/No to 1/0 if present
    if df[target_col].dtype == object:
        df[target_col] = df[target_col].map({'Yes':1, 'No':0})

    # Drop customerID if exists
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # Fill or drop missing values - conservative approach: drop rows with NA
    df = df.dropna()

    # One-hot encode categorical columns
    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y


# -----------------------
# Main pipeline
# -----------------------
if __name__ == '__main__':
    # ----------
    # 1. Load
    # ----------
    try:
        df = load_data('telecom_churn.csv')
    except Exception as e:
        print("Warning: dataset not found. Please place 'telecom_churn.csv' in the working dir or update the path.")
        df = pd.DataFrame()  # empty placeholder

    if df.shape[0] == 0:
        print("Notebook ready. Replace load_data() with your dataset and run.")
    else:
        # ----------
        # 2. Preprocess
        # ----------
        X, y = preprocess(df, target_col='Churn')

        # ----------
        # 3. Train / Validation / Test Split
        # ----------
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

        # ----------
        # 4. Scale features (SVM requires scaling)
        # ----------
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        # ----------
        # 5. Baseline SVM
        # ----------
        baseline = SVC(probability=True, random_state=42)
        baseline.fit(X_train, y_train)

        print("Baseline train acc:", accuracy_score(y_train, baseline.predict(X_train)))
        print("Baseline val acc:", accuracy_score(y_val, baseline.predict(X_val)))

        # ----------
        # 6. Hyperparameter tuning (GridSearchCV)
        # ----------
        param_grid = {
            'C':[0.1, 1, 10, 50],
            'gamma':['scale', 'auto', 0.01, 0.1, 1],
            'kernel':['rbf', 'linear']
        }

        grid = GridSearchCV(SVC(probability=True, random_state=42), param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)

        print("Best params:", grid.best_params_)
        best = grid.best_estimator_

        # ----------
        # 7. Validation and test evaluation
        # ----------
        y_val_pred = best.predict(X_val)
        y_val_prob = best.predict_proba(X_val)[:,1]
        print("Validation Accuracy:", accuracy_score(y_val, y_val_pred))
        print(classification_report(y_val, y_val_pred))
        print("Validation ROC-AUC:", roc_auc_score(y_val, y_val_prob))

        y_test_pred = best.predict(X_test)
        y_test_prob = best.predict_proba(X_test)[:,1]
        print("Test Accuracy:", accuracy_score(y_test, y_test_pred))
        print(classification_report(y_test, y_test_pred))
        print("Test ROC-AUC:", roc_auc_score(y_test, y_test_prob))

        # Confusion matrix heatmap
        cm = confusion_matrix(y_test, y_test_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix (Test)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0,1],[0,1],'--')
        plt.xlabel('FPR')
        plt.ylabel('TPR')
        plt.title('ROC Curve (Test)')
        plt.show()

        # ----------
        # 8. Save model and scaler
        # ----------
        joblib.dump(best, 'svm_churn_model.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        print('Saved model -> svm_churn_model.pkl and scaler -> scaler.pkl')

# -----------------------
# 4. Flask API (save as app.py)
# -----------------------
# Save the following snippet as app.py for quick deployment:

flask_app_code = """
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('svm_churn_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    payload = request.json
    # expecting payload {"data": [feature1, feature2, ...]}
    x = np.array(payload['data']).reshape(1, -1)
    x = scaler.transform(x)
    pred = int(model.predict(x)[0])
    prob = float(model.predict_proba(x)[0][1])
    return jsonify({'churn': pred, 'probability': prob})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
"""

# Write flask snippet to file for convenience
with open('app.py', 'w') as f:
    f.write(flask_app_code)

# -----------------------
# 5. Dockerfile snippet
# -----------------------
# Dockerfile (example)

dockerfile = '''
# Use lightweight python base
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
'''

with open('Dockerfile', 'w') as f:
    f.write(dockerfile)

# requirements.txt
requirements = """
flask
scikit-learn
pandas
numpy
joblib
matplotlib
seaborn
"""
with open('requirements.txt', 'w') as f:
    f.write(requirements)

# -----------------------
# 6. Architecture (ASCII + explanation)
# -----------------------
architecture = '''
Architecture (simple):

[DATA SOURCES] --> [ETL / Preprocessing] --> [MODEL TRAINING (Notebook/Job)] --> [MODEL ARTIFACTS: svm_churn_model.pkl, scaler.pkl]
                                                               |
                                                               v
                                                    [MODEL REGISTRY / S3 / GCS]
                                                               |
                                                               v
[API SERVER (Flask/Docker)] <--> [Load Balancer] <--> [Client: Dashboard / CRM / Marketing System]

Notes:
- ETL: scheduled daily/weekly job to pull fresh data and produce features.
- Training: run periodically (monthly) or when data drift detected.
- Model artifacts saved to a registry / object store.
- Deployment: Docker container runs the Flask API, which the CRM calls with customer features to get churn probability.
- Monitoring: log predictions, track model metrics (ROC-AUC), track data drift, set alerts.
'''

with open('ARCHITECTURE.md', 'w') as f:
    f.write(architecture)

# -----------------------
# 7. Visual Explanation: Decision boundaries
# -----------------------
# We'll create simple 2D example to illustrate tight vs smooth boundaries.

def plot_svm_boundaries():
    from sklearn.datasets import make_circles
    X, y = make_circles(n_samples=300, factor=0.5, noise=0.1, random_state=42)

    # scale
    scaler2 = StandardScaler()
    Xs = scaler2.fit_transform(X)

    # models with different gamma/C
    models = [
        (SVC(C=100, gamma=5, probability=True), 'High C, High gamma (tight boundary)'),
        (SVC(C=0.1, gamma=0.1, probability=True), 'Low C, Low gamma (smooth boundary)')
    ]

    xx, yy = np.meshgrid(np.linspace(Xs[:,0].min()-1, Xs[:,0].max()+1, 300),
                         np.linspace(Xs[:,1].min()-1, Xs[:,1].max()+1, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]

    plt.figure(figsize=(12,5))
    for i, (m, title) in enumerate(models, 1):
        m.fit(Xs, y)
        Z = m.predict(grid).reshape(xx.shape)
        plt.subplot(1,2,i)
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(Xs[:,0], Xs[:,1], c=y, s=20, edgecolor='k')
        plt.title(title)
    plt.tight_layout()
    plt.show()

# Only run plotting if dataset present or user wants visual demo
try:
    plot_svm_boundaries()
except Exception:
    pass

# -----------------------
# 8. README pointers
# -----------------------
readme = '''
How-to (quick):
1. Place your dataset as telecom_churn.csv or update load_data() path.
2. Run this notebook/script to train and save model & scaler.
3. Check grid.best_params_ and adjust param grid if needed.
4. Use app.py to start Flask server locally and test REST API.
5. Build Docker image: docker build -t svm-churn:latest .
6. Run container: docker run -p 5000:5000 svm-churn:latest

Monitoring & next steps:
- Add logging to app.py (request IDs, input hashes, prediction outputs).
- Add model registry (MLflow) and automated retraining pipeline.
- Add CI/CD to build & deploy container to cloud (ECS/GKE).
'''
with open('README_PROJECT.md', 'w') as f:
    f.write(readme)

print('\nFiles created: app.py, Dockerfile, requirements.txt, ARCHITECTURE.md, README_PROJECT.md')
