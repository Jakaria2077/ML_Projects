import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
data = {
    'Horsepower': [120, 220, 100, 210, 130, 200, 110, 250, 115, 190, 90, 205, 125, 195],
    'TopSpeed': [180, 240, 170, 235, 190, 230, 175, 250, 178, 220, 165, 225, 185, 210],
    'Weight': [1200, 1500, 1100, 1550, 1250, 1450, 1150, 1600, 1180, 1400, 1050, 1500, 1220, 1420],
    'Price(k$)': [20, 50, 18, 55, 22, 48, 19, 70, 21, 45, 16, 50, 23, 40],
    'Category': [
        'Economy', 'Luxury', 'Economy', 'Luxury', 'Economy', 'Luxury',
        'Economy', 'Luxury', 'Economy', 'Luxury', 'Economy', 'Luxury',
        'Economy', 'Luxury'
    ]
}
df = pd.DataFrame(data)

hp = np.array(data['Horsepower']).reshape(-1, 1)
top_speed = np.array(data['TopSpeed']).reshape(-1, 1)
weight = np.array(data['Weight']).reshape(-1, 1)
price = np.array(data['Price(k$)']).reshape(-1, 1)

x = np.column_stack((hp, top_speed, weight, price))
y = np.array(data['Category'])

model = KNeighborsClassifier()
model.fit(x,y)

input_hp = int(input("Enter your car's HorsePower : "))
input_top_speed = int(input("Enter your car's Top Speed : "))
input_weight = int(input("Enter your car's weight : "))
input_price  = int(input("Enter your car's price : "))

used_x = np.column_stack((input_hp, input_top_speed, input_weight, input_price))

prediction = model.predict(used_x)
print(f"According to the given data your car is a {prediction} class car")



