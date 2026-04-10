# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview
This project predicts house prices based on structured tabular data using machine learning techniques.  
It includes data preprocessing, feature engineering, model training, and evaluation using an XGBoost regressor.

---

## 🎯 Objective
To build a regression model that can accurately predict house prices using historical housing data.

---

## ⚙️ Technologies Used
- Python 🐍
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib / Seaborn

---

## 🧠 Machine Learning Pipeline

The project follows a structured ML workflow:

1. Data Loading
2. Data Cleaning & Preprocessing
   - Handling missing values
   - One-hot encoding categorical variables
3. Feature Selection
4. Model Training (XGBoost Regressor)
5. Model Evaluation

---

## 📊 Model Performance

Evaluation metrics used:
- Mean Absolute Error (MAE)
- R² Score

---

## 📈 Key Results
- Model: XGBRegressor
- Evaluation: MAE and R² score on validation set
- Visualization: Actual vs Predicted values scatter plot

---

## 📁 Project Structure
housing-price-ml/
│
├── data/
│ └── train.csv
│
├── notebook/
│ └── exploration.ipynb
│
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── evaluate.py
│
├── main.py
├── requirements.txt
└── README.md


---

## ▶️ How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the model
python main.py


📌 Author

Leandro Angelo Trinidad
Machine Learning Student | Computer Engineering