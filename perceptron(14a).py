import cv2
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

X = []
y = []

DATASET = "dataset"
IMG_SIZE = 64

for label in os.listdir(DATASET):

    folder = os.path.join(DATASET, label)

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        X.append(img.flatten())
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Tong so anh:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Perceptron(max_iter=1000)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy =", accuracy_score(y_test, pred))