# TASK 4: Sales Prediction using Python 
# ● Predict future sales based on factors like advertising spend, target segment and platform. 
# ● Prepare data through cleaning, transformation and feature selection. 
# ● Use regression or time series models to forecast sales. 
# ● Analyze how changes in advertising impact sales outcomes. 
# ● Deliver actionable insights for business marketing strategies. 


from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from  sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd

data = pd.read_csv("Advertising.csv")

df = data.copy()
df.drop('Unnamed: 0', axis = 1, inplace = True)

print(df.head())

print(df.info())
print(df.describe())

print(df.isnull().sum())


plt.figure(figsize=(10,5))
plt.scatter(df['TV'], df['Sales'],label = 'Tv')
plt.scatter(df['Radio'], df['Sales'], color = 'green', label = 'radio')
plt.scatter(df['Newspaper'], df['Sales'],label = 'newspaper')
plt.legend()
plt.ylabel("sales")
plt.show()

print(df.corr())


X = df.drop('Sales' , axis= 1)
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y , test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print(mae)
print(mse)
print(rmse)
print(r2)