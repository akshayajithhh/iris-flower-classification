\
# 🌸 Iris Flower Classification using Machine Learning

> A beginner-friendly Machine Learning project built with **Python**, **Pandas**, and **Scikit-learn**.

> **Note:** This README is designed as both project documentation and study notes.

---

# Table of Contents

1. Project Overview
2. What is Machine Learning?
3. Types of Machine Learning
4. Why the Iris Dataset?
5. Dataset Description
6. Project Workflow
7. Project Structure
8. Technologies Used
9. Installation
10. Source Code
11. Concepts Used
12. Common Beginner Mistakes
13. Interview Questions
14. Future Improvements

---

# 1. Project Overview

The objective of this project is to build a Machine Learning model that predicts the species of an Iris flower using four flower measurements.

This project emphasizes understanding every line of code rather than simply running a library.

---

# 2. What is Machine Learning?

Machine Learning is a branch of Artificial Intelligence where a computer learns patterns from data instead of being explicitly programmed with every rule.

Traditional Programming

Input + Rules → Output

Machine Learning

Input + Correct Output → Model Learns Rules → Prediction

---

# 3. Types of Machine Learning

- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

This project uses **Supervised Learning** because the correct flower species is already known.

It is also a **Classification** problem because the model predicts one category from multiple possible categories.

---

# 4. Why the Iris Dataset?

The Iris dataset was introduced by Ronald A. Fisher.

It contains:

- 150 flowers
- 3 species
- 4 input features

Species:

- Setosa
- Versicolor
- Virginica

Features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

---

# 5. Dataset Description

| Feature | Description |
|---------|-------------|
| Sepal Length | Length of the sepal |
| Sepal Width | Width of the sepal |
| Petal Length | Length of the petal |
| Petal Width | Width of the petal |
| Species | Target label |

---

# 6. Project Workflow

Dataset
↓
Load Dataset
↓
Create DataFrame
↓
Separate Features and Target
↓
Train-Test Split
↓
Create Decision Tree
↓
Train Model
↓
Predict
↓
Evaluate Accuracy

---

# 7. Project Structure

```text
iris-flower-classification/
│
├── README.md
├── iris_classifier.py
├── requirements.txt
├── .gitignore
├── LICENSE
├── docs/
└── screenshots/
```

---

# 8. Technologies Used

- Python
- Pandas
- Scikit-learn

---

# 9. Installation

```bash
git clone <repository-url>

cd iris-flower-classification

pip install -r requirements.txt

python iris_classifier.py
```

---

# 10. Source Code

```python
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy*100:.2f}%")
```

---

# 11. Concepts Used

## Python

- Modules
- Functions
- Classes
- Objects
- Methods

## Pandas

- DataFrame
- Series
- drop()
- head()

## Machine Learning

- Dataset
- Features
- Target
- Training
- Testing
- Prediction
- Accuracy

## Scikit-learn

- load_iris()
- train_test_split()
- DecisionTreeClassifier()
- fit()
- predict()
- accuracy_score()

---

# 12. Common Beginner Mistakes

- Training and testing on the same dataset
- Predicting with `y_test`
- Forgetting `random_state`
- Mixing features and target
- Ignoring data exploration

---

# 13. Interview Questions

1. What is Machine Learning?
2. What is Supervised Learning?
3. What is Classification?
4. What is a feature?
5. What is a target?
6. Why use the Iris dataset?
7. Why use `train_test_split()`?
8. What does `random_state` do?
9. Difference between `fit()` and `predict()`?
10. What is a DataFrame?

---

# 14. Future Improvements

- Predict from user input
- Visualize the decision tree
- Compare multiple classifiers
- Build a Streamlit web app
- Add confusion matrix
- Add feature importance

---

## Author

Created as part of a Machine Learning learning journey with a focus on understanding concepts from first principles.
