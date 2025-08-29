from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
import numpy as np

data = {
    'Age': [16, 25, 35, 45, 21, 29, 40, 18, 33, 50],
    'Internet_Speed': ['Fast', 'Medium', 'Slow',
         'Fast', 'Medium', 'Slow', 'Fast', 'Slow', 'Medium', 'Fast'],
    'Streaming_Hours_per_Day': [4, 2, 1, 3, 5, 2, 3, 4, 2, 1],
    'Region': ['Urban', 'Urban', 'Rural', 'Urban', 
        'Rural', 'Urban', 'Rural', 'Urban', 'Rural', 'Urban'],
    'Monthly_Data_Usage_GB': [35, 25, 10, 28, 40, 20, 22, 33, 18, 15]
}

age = np.array(data['Age']).reshape(-1,1)
speed = np.array(data['Internet_Speed']).reshape(-1,1)
hours = np.array(data['Streaming_Hours_per_Day']).reshape(-1,1)
region = np.array(data['Region']).reshape(-1,1)

speed_encoder = OneHotEncoder(sparse_output=False)
encoded_speed = speed_encoder.fit_transform(speed)

region_encoder = OneHotEncoder(sparse_output=False)
encoded_region = region_encoder.fit_transform(region)

x = np.hstack((age, encoded_speed, hours, encoded_region))
y = np.array(data['Monthly_Data_Usage_GB'])

model = LinearRegression()
model.fit(x,y)

input_age = int(input("Enter your age : "))
input_speed = input("Enter your internet speed(Slow/Medium/Fast) : ")
input_hours = int(input("Enter your screen time(per_day) : "))
input_region = input("Enter your region(Urban/Rural) : ")

input_speed_encoded = speed_encoder.transform([[input_speed]])
input_region_encoded = region_encoder.transform([[input_region]])

used_x = np.hstack(([[input_age]], input_speed_encoded, [[input_hours]], input_region_encoded))

prediction = model.predict(used_x)
print(f"Acording to the data you gave, your internet use is : {prediction}GB per month")
