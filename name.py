# PASS/FAIL PREDICTION USING LOGISTIC REGRESSION

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Create Dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8,
                    2, 3, 5, 6, 7, 8, 4, 9],

    "attendance": [40, 45, 50, 60, 70, 75, 85, 90,
                   50, 55, 65, 80, 90, 95, 60, 98],

    "previous_marks": [25, 30, 35, 40, 55, 60, 70, 85,
                       28, 38, 50, 65, 75, 90, 45, 95],

    "passed": [0, 0, 0, 0, 1, 1, 1, 1,
               0, 0, 1, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

print("STUDENT PASS/FAIL DATASET")
print(df)

# Step 3: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Define Features and Target
X = df[["study_hours", "attendance", "previous_marks"]]
y = df["passed"]

# Step 5: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25,
    random_state=42, stratify=y
)

# Step 6: Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Step 7: Predict Test Data
y_pred = model.predict(X_test)

print("\nActual Results:")
print(y_test.values)

print("\nPredicted Results:")
print(y_pred)

# Step 8: Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, zero_division=0
))

# Step 9: Predict New Student
new_student = pd.DataFrame({
    "study_hours": [7],
    "attendance": [85],
    "previous_marks": [75]
})

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

print("\nNEW STUDENT PREDICTION")

if prediction[0] == 1:
    print("Result: PASS")
else:
    print("Result: FAIL")

print("Fail Probability:", probability[0][0])
print("Pass Probability:", probability[0][1])

# Step 10: Actual vs Predicted Graph
plt.figure(figsize=(9, 5))

students = range(1, len(y_test) + 1)

plt.plot(
    students, y_test.values,
    marker='o', label='Actual Results'
)

plt.plot(
    students, y_pred,
    marker='s', label='Predicted Results'
)

plt.xlabel("Student Number")
plt.ylabel("Result (0 = Fail, 1 = Pass)")
plt.title("Actual vs Predicted Pass/Fail Results")

plt.xticks(list(students))
plt.yticks([0, 1], ["FAIL", "PASS"])

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Step 11: Pass/Fail Distribution Graph
plt.figure(figsize=(7, 5))

pass_count = sum(df["passed"] == 1)
fail_count = sum(df["passed"] == 0)

plt.bar(
    ["PASS", "FAIL"],
    [pass_count, fail_count]
)

plt.xlabel("Student Result")
plt.ylabel("Number of Students")
plt.title("Student Pass/Fail Distribution")

plt.grid(axis='y')
plt.tight_layout()
plt.show()

print("\nPROJECT COMPLETED SUCCESSFULLY!")
