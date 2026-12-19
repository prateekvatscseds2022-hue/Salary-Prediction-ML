import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
# Load the dataset
df=pd.read_csv("dataset/Salary_data.csv")
print("Columns:",df.columns.tolist())
df.columns=df.columns.str.strip()
print(df.head())

df.columns=(df.columns.str.strip().str.replace(r"[\s_]+", "",regex=True).str.lower())


print("\nFirst 5 rows")
print(df.head())

print("\nDataset Info")
print(df.shape)

print("\nDataset Description")
print(df.describe())

# Visualize the dataset

plt.figure(figsize=(8, 5))
sns.scatterplot(x=df.iloc[:, 0], y=df.iloc[:, 1])
# sns.scatterplot(x='YearsExperience', y='Salary', data=df)  

plt.title('Experience vs Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.grid(True)

plt.show()

# data preprocessing

# Independent Variable 
X=df.iloc[:,0:1]

# Dependent Variable 
y=df.iloc[:, 1]

print("\nIndependent Variable (X):")
print(X.head())

print("\nDependent Variable (y):")
print(y.head())

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)


# saplit the dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Set Shape:",X_train.shape)
print("Testing Set Shape:",X_test.shape)

# Model Training
# Create Model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed.")

print("\nModel Coefficient:", model.coef_)
print("Model Intercept:", model.intercept_)


# Visualize the regression line with training data

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))

# Actual data points
plt.scatter(X_train, y_train, color='blue', label='Actual Salary')

# Predicted regression line
plt.plot(X_train, model.predict(X_train), color='red', label='Regression Line')

plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Regression Line with Training Data')
plt.legend()    
plt.grid(True)

plt.show()



# Model Evaluation
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import numpy as np

y_pred = model.predict(X_test)

print("\nModel Evaluation Metrics:")
print(y_test.values)
print("\nActual Salaries:")
print(y_pred)

# Mean absolute Error
mae = mean_absolute_error(y_test, y_pred)
print("\nMean Absolute Error (MAE):", mae)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error (MSE):", mse)

# Root Mean Squared Error
rmse = np.sqrt(mse)
print("Root Mean Squared Error (RMSE):", rmse)

# R2 Score

r2= r2_score(y_test, y_pred)
print("R2 Score:", r2)

print("\nModel Evaluation Completed.")

print("MAE:", mae) 
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)

plt.figure(figsize=(8, 5))
plt.scatter(y_test,y_pred)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary")
plt.grid(True)

plt.show()

# Save trained model

joblib.dump(model, 'salary_model.pkl')
print("Model saved successfully")

# # Load trained model
# model = joblib.load('salary_model.pkl')

# # take user input
# experience=float(input("Enter years of experience: "))

# # Prepare input in the same format as training
# feature_name=model.feature_names_in_[0]
# input_data=pd.DataFrame({feature_name:[experience]})

# # Predict salary
# predicted_salary=model.predict(input_data)

# print("\nPredicted Salary: INR",round(predicted_salary[0],2))