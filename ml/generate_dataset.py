import pandas as pd
import random

data = []

for _ in range(1000):
    attendance = random.randint(40, 100)
    study_hours = random.randint(1, 8)
    internal_marks = random.randint(30, 100)

    # Simple rule for result
    result = 1 if (attendance > 65 and internal_marks > 50) else 0

    data.append([
        attendance, study_hours, internal_marks, result
    ])

df = pd.DataFrame(data, columns=[
    "attendance", "study_hours", "internal_marks", "result"
])

df.to_csv(r"C:\Users\hp\OneDrive\Desktop\Student Performance Prediction & Analytics System\ml\StudentsPerformance.csv", index=False)
print("✅ student_performance.csv generated successfully")
