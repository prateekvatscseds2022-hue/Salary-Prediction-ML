💰 Salary Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts employee salaries based on years of professional experience using Linear Regression and Python.

The project demonstrates the complete ML workflow, from data preparation and exploratory data analysis to model training, evaluation, prediction, and interactive dashboard development.

🚀 Project Overview

The objective of this project is to build a Machine Learning model that learns the relationship between years of experience and salary and uses that relationship to estimate salaries for new inputs.

✨ Features

- Salary prediction based on years of experience.
- Exploratory Data Analysis (EDA).
- Data visualization using Matplotlib and Seaborn.
- Linear Regression model training.
- Train-test splitting.
- Model evaluation using MAE, MSE, RMSE and R² Score.
- Model saving and loading using Joblib.
- Interactive dashboard using Streamlit.
- Actual vs Predicted salary visualization.

🛠️ Technologies Used

Technology| Purpose
Python| Programming language
Pandas| Data manipulation
NumPy| Numerical operations
Matplotlib| Data visualization
Seaborn| Statistical visualization
Scikit-learn| Machine Learning
Joblib| Model serialization
Streamlit| Web application

📂 Project Structure

Salary-Prediction/
│
├── dataset/
│   └── Salary_data.csv
│
├── create_dataset.py
├── train.py
├── predict.py
├── app.py
├── salary_model.pkl
├── requirements.txt
└── README.md

⚙️ Installation and Setup

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project folder

cd Salary-Prediction

3. Install dependencies

pip install -r requirements.txt

4. Train the Machine Learning model

python train.py

This trains the Linear Regression model and saves it as "salary_model.pkl".

5. Run salary prediction

python predict.py

6. Launch the Streamlit application

streamlit run app.py

🧠 Machine Learning Workflow

1. Dataset creation and collection.
2. Exploratory Data Analysis.
3. Data preprocessing.
4. Feature selection.
5. Train-test split (80:20).
6. Linear Regression model training.
7. Model evaluation.
8. Salary prediction.
9. Streamlit dashboard development.

📊 Model Evaluation

The model is evaluated using:

- MAE: Mean Absolute Error.
- MSE: Mean Squared Error.
- RMSE: Root Mean Squared Error.
- R² Score: Coefficient of Determination.

🎯 Learning Outcomes

Through this project, I learned:

- How to work with datasets using Pandas.
- How to perform exploratory data analysis.
- How Linear Regression works.
- How to train and evaluate an ML model.
- How to save and reuse trained models.
- How to build an interactive ML application using Streamlit.

⚠️ Disclaimer

This is a beginner educational project using a small illustrative dataset. Its predictions are not validated against real-world salary data and should not be used for employment or compensation decisions.

👨‍💻 Author Prateek Vats

Developed as a beginner Machine Learning project to gain practical experience in Data Science and model deployment.

Project: Salary Prediction Using Machine Learning

Category: Supervised Machine Learning – Regression

Status: Completed – Beginner Version

#Project Screenshot
![Salary Dashboard](screenshots/salary-dashboard.png)

