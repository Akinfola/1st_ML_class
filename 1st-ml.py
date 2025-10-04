# Gender prediction using decision tree classifier in python 
from sklearn import tree



features = [[150,40], [160,45], [170,65]]
labels =   ["girl",  "boy",  "boy"]

clf = tree.DecisionTreeClassifier()
clf.fit(features, labels)
print(clf.predict([[160, 50]]))

# Odd or Even number prediction using decision tree classifier in python
from sklearn.tree import DecisionTreeClassifier
import numpy as np
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array ([1,0,1,0,1,0])

model = DecisionTreeClassifier()
model.fit(X, y)

print(model.predict([[5]]))


# when a number is odd, it predicts 1
# when a number is even, it predicts 0
