import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("data.csv")

X = data[["StudyHours", "Attendance", "PreviousMarks"]]
y = data["Result"]

model = DecisionTreeClassifier()
model.fit(X, y)

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))
previous_marks = float(input("Enter Previous Marks: "))

prediction = model.predict([[study_hours, attendance, previous_marks]])

print("Predicted Result:", prediction[0])