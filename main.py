import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
print(type(iris))

df=pd.DataFrame(
    iris.data,
   columns=iris.feature_names
)

df["species"]=iris.target
x=df.drop("species",axis=1)
y=df["species"]

x_train,x_test,y_train,y_test=train_test_split(
x,
y,
test_size=0.2,
random_state=4
)

model=DecisionTreeClassifier()

model.fit(x_train,y_train)


predictions=model.predict(x_test)

accuracy=accuracy_score(
    y_test,
    predictions
)

print(f"Accuracy : {accuracy*100:.2f}%")