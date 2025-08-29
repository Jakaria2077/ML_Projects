from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import numpy as np

data = {
    'RAM': [4, 8, 16, 8, 32, 16],
    'Storage': [256, 512, 1024, 512, 2048, 1024],
    'Processor': [2.4, 2.8, 3.0, 2.5, 3.2, 3.0],
    'Price': [40000, 50000, 70000, 52000, 90000, 75000]
}

x = np.column_stack((data['RAM'], data['Storage'], data['Processor']))
y = np.array(data['Price'])

scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x)

model = LinearRegression()
model.fit(x_scaled, y)

input_ram = int(input("Enter your laptop's RAM : "))
input_storage = int(input("Enter your laptop's storage : "))
input_processor = int(input("Enter your laptop's processor : "))

used_x = np.array([[input_ram, input_storage, input_processor]])
input_scaled = scaler.transform(used_x)

prediction = model.predict(input_scaled)
print(f"According to the data you gave, the price of your laptop should be {prediction}₹")