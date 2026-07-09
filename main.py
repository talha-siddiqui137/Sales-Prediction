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


X = df.drop(['Sales','Newspaper'] , axis= 1)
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

plt.figure(figsize=(6,6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)
plt.show()




print("Intercept:", model.intercept_)

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)



result = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": predictions
})

print(result.head(10))


new_data = pd.DataFrame({
    "TV": [200],
    "Radio": [30]
})

future_sales = model.predict(new_data)

print("Predicted Future Sales:", future_sales[0])



plt.figure(figsize=(5,4))
plt.bar(coefficients["Feature"], coefficients["Coefficient"])
plt.xlabel("Advertising Platform")
plt.ylabel("Coefficient")
plt.title("Impact of Advertising on Sales")
plt.show()



plt.figure(figsize=(6,6))
plt.scatter(y_test, predictions)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.grid(True)
plt.show()


print('''Business Insights

TV advertising has the strongest relationship with sales.
Radio advertising also contributes significantly to sales.
Newspaper advertising showed a weak relationship and was removed during feature selection.
The final Linear Regression model achieved an R² score of approximately 0.90, indicating that it explains about 90% of the variation in sales.
The low MAE (≈1.44) and RMSE (≈1.77) indicate good prediction accuracy.
Businesses should prioritize investment in TV and Radio advertising to maximize sales.
The trained model can be used to estimate future sales for different advertising budgets.''')