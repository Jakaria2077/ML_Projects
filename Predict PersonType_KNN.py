from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

x = [
    [160, 55, 2], [170, 70, 4], [175, 65, 3], [180, 85, 1],
    [165, 60, 5], [155, 50, 2], [185, 90, 1], [168, 58, 3],
    [172, 78, 6], [178, 75, 4], [162, 52, 3], [177, 83, 5],
    [160, 45, 1], [165, 68, 4], [182, 79, 2], [174, 72, 4],
    [158, 49, 6], [169, 67, 2], [180, 77, 3], [176, 64, 1]
]

y = [
    'fit', 'fit', 'fit', 'fit',
    'unfit', 'fit', 'fit', 'fit',
    'unfit', 'fit', 'fit', 'unfit',
    'fit', 'unfit', 'fit', 'fit',
    'unfit', 'fit', 'fit', 'fit'
]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = KNeighborsClassifier()
model.fit(x_train, y_train)
print(x_test)

prediction = model.predict(x_test)
print(f"According to the x_test data the people are: {prediction}")