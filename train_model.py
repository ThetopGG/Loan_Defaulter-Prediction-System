import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv("loan_dataset.csv")

# ============================================
# REMOVE ID COLUMN
# ============================================

if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)

# ============================================
# SELECT IMPORTANT FEATURES
# ============================================

df = df[
    [
        'Income',
        'Age',
        'Experience',
        'CURRENT_JOB_YRS',
        'CURRENT_HOUSE_YRS',
        'Married/Single',
        'House_Ownership',
        'Car_Ownership',
        'Risk_Flag'
    ]
]

# ============================================
# ENCODE CATEGORICAL FEATURES
# ============================================

encoder = LabelEncoder()

categorical_cols = [
    'Married/Single',
    'House_Ownership',
    'Car_Ownership'
]

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# ============================================
# FEATURES AND TARGET
# ============================================

X = df.drop("Risk_Flag", axis=1)
y = df["Risk_Flag"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ============================================
# HANDLE IMBALANCED DATA
# ============================================

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

# ============================================
# XGBOOST MODEL
# ============================================

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# ============================================
# TRAIN MODEL
# ============================================

model.fit(X_train, y_train)

# ============================================
# PREDICTIONS
# ============================================

pred = model.predict(X_test)

# ============================================
# ACCURACY
# ============================================

accuracy = accuracy_score(y_test, pred)

print("\n===================================")
print("MODEL ACCURACY")
print("===================================\n")

print("Accuracy:", accuracy)

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================\n")

print(classification_report(y_test, pred))

# ============================================
# CONFUSION MATRIX
# ============================================

print("\n===================================")
print("CONFUSION MATRIX")
print("===================================\n")

cm = confusion_matrix(y_test, pred)

print(cm)

# ============================================
# DISPLAY CONFUSION MATRIX GRAPH
# ============================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low Risk", "High Risk"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()

# ============================================
# FEATURE IMPORTANCE GRAPH
# ============================================

importance = model.feature_importances_

features = X.columns

plt.figure(figsize=(10,5))

plt.bar(features, importance)

plt.title("Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# ============================================
# SAVE MODEL
# ============================================

joblib.dump(model, "model.pkl")

print("\n===================================")
print("MODEL SAVED SUCCESSFULLY")
print("===================================\n")