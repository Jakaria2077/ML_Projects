import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

dataset = {
    "Hours_Studied": [2, 5, 1, 7, 8, 3, 4, 6, 9, 2, 5, 8, 1, 7, 6, 4, 3, 9, 10, 2],
    "Attendance(%)": [60, 85, 55, 90, 95, 70, 75, 88, 98, 65, 80, 92, 50, 86, 84, 73, 68, 97, 99, 62],
    "Sleep_Hours": [8, 6, 5, 7, 6, 8, 7, 6, 5, 8, 6, 6, 4, 7, 7, 7, 8, 5, 6, 8],
    "Internet_Use(hrs)": [5, 2, 6, 1, 2, 4, 3, 2, 1, 5, 3, 2, 7, 2, 3, 4, 5, 1, 2, 6],
    "Pass_Fail": ["Fail", "Pass", "Fail", "Pass", "Pass", "Fail", "Pass", "Pass", "Pass", 
                  "Fail", "Pass", "Pass", "Fail", "Pass", "Pass", "Pass", "Fail", "Pass", "Pass", "Fail"]
}

std = np.array(dataset["Hours_Studied"]).reshape(-1,1)
attend = np.array(dataset["Attendance(%)"]).reshape(-1,1)
sleep = np.array(dataset["Sleep_Hours"]).reshape(-1,1)
internet = np.array(dataset["Internet_Use(hrs)"]).reshape(-1,1)
P_F = np.array(dataset["Pass_Fail"])


P_F_encoder = LabelEncoder()
encoded_P_F = P_F_encoder.fit_transform(P_F)

x = np.hstack((std, attend, sleep, internet))
y = encoded_P_F

model_1 = DecisionTreeClassifier(criterion="entropy", max_depth=2)
model_1.fit(x, y)

model_2 = DecisionTreeClassifier(criterion="entropy", max_depth=3)
model_2.fit(x,y)

used_std = int(input("Enter the number of hours you study: "))
used_attend = int(input("Enter your attendent(%): "))
used_sleep = int(input("Enter the number of hours you sleep: "))
used_internet = int(input("Enter the number of hours you use in internet: "))

us_std = np.array([used_std]).reshape(-1,1)
us_att = np.array([used_attend]).reshape(-1,1)
us_slep = np.array([used_sleep]).reshape(-1, 1)
us_int = np.array([used_internet]).reshape(-1, 1)

used_x = np.hstack((us_std, us_att, us_slep, us_int))

prediction_1 = model_1.predict(used_x)
accuracy = accuracy_score()