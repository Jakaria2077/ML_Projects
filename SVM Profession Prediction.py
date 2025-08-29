import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import OneHotEncoder

data = {
    'age': [22, 35, 26, 40, 28, 45, 23, 34, 29, 50, 30, 31],
    'gender': ['male', 'female', 'female', 'male', 'female', 'male', 'male', 'female', 'male', 'female', 'female', 'male'],
    'education_level': ['bachelor', 'phd', 'master', 'phd', 'bachelor', 'master', 'bachelor', 'master', 'phd', 'phd', 'bachelor', 'master'],
    'experience_years': [2, 10, 5, 15, 4, 20, 3, 8, 7, 18, 6, 9],
    'profession': ['engineer', 'scientist', 'teacher', 'scientist', 'engineer', 'teacher', 'engineer', 'teacher', 'scientist', 'scientist', 'engineer', 'teacher']
}

age = np.array(data['age']).reshape(-1, 1)
gender = np.array(data['gender']).reshape(-1, 1)
edu_level = np.array(data['education_level']).reshape(-1,1)
experience = np.array(data['experience_years']).reshape(-1, 1)
y = np.array(data['profession'])

gender_encoder = OneHotEncoder(sparse_output= False)
encoded_gender = gender_encoder.fit_transform(gender)

edu_level_encoder = OneHotEncoder(sparse_output= False)
encoded_edu_level = edu_level_encoder.fit_transform(edu_level)

x = np.hstack((age, encoded_gender, encoded_edu_level, experience))


model = SVC()
model.fit(x,y)

input_age = [[int(input("Enter Your Age : "))]]
input_gender = [[input("Enter Your Gender(male/female) : ")]]
input_edu_level = [[input("Enter Your Eduction Level(bachelor/phd/master) : ")]]
input_experience = [[int(input("Enter Your Experience(years) : "))]]

encoded_input_gender = gender_encoder.transform(input_gender)
encoded_input_edu_level = edu_level_encoder.transform(input_edu_level)

used_x = np.hstack((input_age, encoded_input_gender, encoded_input_edu_level, input_experience))

prediction = model.predict(used_x)
print(f"Accourding to the data you gave, your profession is : {prediction[0]}")

