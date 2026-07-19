# Disease Prediction using Diabetes Dataset

# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    xgb_available = True
except ImportError:
    xgb_available = False

# Step 2: Load Dataset
df = pd.read_csv("diabetes.csv")

# Step 3: Show Dataset
print("First 5 Rows:")
print(df.head())

# Step 4: Select Features and Target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Step 5: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 6: Scale Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 7: Train Model
model = LogisticRegression()
model.fit(X_train, y_train)
# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("\n===== Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, lr_pred))

# SVM
svm = SVC()
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

print("\n===== SVM =====")
print("Accuracy:", accuracy_score(y_test, svm_pred))

# Random Forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("\n===== Random Forest =====")
print("Accuracy:", accuracy_score(y_test, rf_pred))

# XGBoost (Optional)
if xgb_available:
    xgb = XGBClassifier(eval_metric="logloss")
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    print("\n===== XGBoost =====")
    print("Accuracy:", accuracy_score(y_test, xgb_pred))
else:
    print("\nXGBoost is not installed.")

# Step 8: Make Predictions
y_pred = model.predict(X_test)

# Step 9: Evaluate Model
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 10: Predict New Patient
print("\nPredict Disease for a New Patient")

patient = [[6, 148, 72, 35, 0, 33.6, 0.627, 50]]

patient = scaler.transform(patient)

prediction = model.predict(patient)

if prediction[0] == 1:
    print("Result: Patient is likely to have Diabetes.")
else:
    print("Result: Patient is not likely to have Diabetes.")
    import matplotlib.pyplot as plt

algorithms = ["Logistic Regression", "SVM", "Random Forest"]
accuracies = [
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, svm_pred),
    accuracy_score(y_test, rf_pred)
]

if xgb_available:
    algorithms.append("XGBoost")
    accuracies.append(accuracy_score(y_test, xgb_pred))

plt.figure(figsize=(8,5))
plt.bar(algorithms, accuracies)
plt.title("Disease Prediction Model Accuracy")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

for i, acc in enumerate(accuracies):
    plt.text(i, acc + 0.01, f"{acc:.2f}", ha="center")

plt.show()