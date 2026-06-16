import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = pd.read_csv("student.csv")
print(data)

x = data[["study_hours","attendance"]]
y = data["marks"]
print(x)
print(y)

model = LinearRegression()
model.fit(x, y)
print("Model trained succesfully")

hours = float(input("Enter study hours:"))
attendence = float(input("Enter attendence %:"))
prediction = model.predict([[hours, attendence]])
marks = round(min(prediction[0], 100), 2)
print(f"Predicted Marks: {marks}")

if marks >= 90:
    grade = "A"
elif marks >= 75:
    grade = "B"
elif marks>= 60:
    grade = "C"
elif marks >=35:
    grade = "D"
else:
    grade = "Fail"
print(f"Grade: {grade}")

plt.figure(figsize=(8,5))
plt.scatter(data["study_hours"], y, color="steelblue", label="Actual Students")
plt.plot(data['study_hours'], model.predict(x), color="orange",label="Regression  line")
plt.scatter(hours, marks, s=150, color="red",label="your Prediction")
plt.text(hours + 0.1, marks, f"{marks} ({grade})", fontsize=10, color="red")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Predictor")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()