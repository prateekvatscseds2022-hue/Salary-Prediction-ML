import pandas as pd 
import joblib 

# Load trained model
model = joblib.load('salary_model.pkl')

# take user input
experience=float(input("Enter years of experience: "))

# Prepare input in the same format as training
feature_name=model.feature_names_in_[0]
input_data=pd.DataFrame({feature_name:[experience]})

# Predict salary
predicted_salary=model.predict(input_data)

print("\nPredicted Salary: INR",round(predicted_salary[0],2))