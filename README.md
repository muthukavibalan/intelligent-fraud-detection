# Intelligent Fraud Detection System for Digital Transactions

A Flask web application that uses machine learning to flag suspicious digital transactions by analyzing patterns like amount, time, and location.

## Features
- User registration and login
- Transaction fraud prediction (genuine vs. fraudulent)
- Two trained models: Decision Tree and Random Forest
- Simple web interface built with HTML templates

## Tech Stack
Python, Flask, scikit-learn, Pandas, NumPy, SQL, HTML

## Project Structure
- `app.py`: Flask web app (routes, login, predictions)
- `Main.py`: data preprocessing and model training
- `model_dt.pickle`, `model_rf.pickle`: trained models
- `templates/`: index, login and register pages

## How to Run
1. Clone the repo
2. Install dependencies: `pip install flask pandas numpy scikit-learn`
3. Run the app: `python app.py`
4. Open `http://127.0.0.1:5000` in your browser

## Author
Muthukavibalan M
