import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# Select features
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

df = df[features + [target]]
df = df.dropna()

# Split data
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

# Test prediction
sample = [[1500, 3, 2]]
print("Predicted Price:", model.predict(sample))



tree = DecisionTreeRegressor()
tree.fit(X_train, y_train)

tree_pred = tree.predict(X_test)

tree_rmse = np.sqrt(mean_squared_error(y_test, tree_pred))
print("Decision Tree RMSE:", tree_rmse)

print("Linear Regression RMSE:", rmse)

plt.scatter(X_test['GrLivArea'], y_test)
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.show()


