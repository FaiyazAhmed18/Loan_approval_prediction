# Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Step 2: Load Dataset
df = pd.read_csv("Loan-Approval-Prediction-Dataset.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("✅ Dataset loaded successfully!\n")
print("Columns:", df.columns.tolist())
print("\nMissing values before handling:\n", df.isnull().sum())

# Step 3: Handle Missing Values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

print("\n✅ Missing values handled!\n")

# Step 4: Encode Categorical Variables
label_enc = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = label_enc.fit_transform(df[col])

# Step 5: Define Features and Target
target_column = 'loan_status'  # change this if your dataset uses another target name
X = df.drop(columns=[target_column])
y = df[target_column]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 7: Handle Imbalanced Data using SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\n✅ After SMOTE:")
print(y_train_res.value_counts())

# Step 8: Scale Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# Step 9: Train Logistic Regression
log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train_scaled, y_train_res)
log_pred = log_model.predict(X_test_scaled)

# Step 10: Train Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train_res, y_train_res)
tree_pred = tree_model.predict(X_test)

# Step 11: Evaluate Models
print("\n📊 Logistic Regression Report:")
print(classification_report(y_test, log_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))

print("\n🌳 Decision Tree Report:")
print(classification_report(y_test, tree_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, tree_pred))

# Step 12: Compare Performance
from sklearn.metrics import precision_score, recall_score, f1_score

metrics = {
    "Model": ["Logistic Regression", "Decision Tree"],
    "Precision": [
        precision_score(y_test, log_pred, zero_division=0),
        precision_score(y_test, tree_pred, zero_division=0)
    ],
    "Recall": [
        recall_score(y_test, log_pred, zero_division=0),
        recall_score(y_test, tree_pred, zero_division=0)
    ],
    "F1-Score": [
        f1_score(y_test, log_pred, zero_division=0),
        f1_score(y_test, tree_pred, zero_division=0)
    ]
}

print("\n📈 Model Comparison:\n")
print(pd.DataFrame(metrics))
