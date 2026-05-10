


import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
housing = fetch_california_housing()
dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset["price"] = housing.target

# Split
x = dataset.iloc[:,:-1]
y = dataset.iloc[:,-1]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3,random_state=42)

# Scaling
scaler = StandardScaler()
x_train_norm = scaler.fit_transform(x_train)
x_test_norm = scaler.transform(x_test)

# Train model
model = LinearRegression()
model.fit(x_train_norm, y_train)

# Save model & scaler
pickle.dump(model, open("model.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))

print("model.pkl and scaler.pkl saved")
