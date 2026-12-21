from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import pickle

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# SQLite DB setup
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)

# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# Running totals shown on the dashboard (one row, updated after every analysis)
class Stats(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    fraud_count = db.Column(db.Integer, nullable=False, default=0)
    safe_count = db.Column(db.Integer, nullable=False, default=0)

def get_stats():
    stats = db.session.get(Stats, 1)
    if stats is None:
        stats = Stats(id=1, fraud_count=0, safe_count=0)
        db.session.add(stats)
        db.session.commit()
    return stats

@app.context_processor
def inject_stats():
    # Makes `stats` available in every template render (the dashboard cards).
    stats = get_stats()
    return {'stats': {'fraud': stats.fraud_count,
                      'safe': stats.safe_count,
                      'total': stats.fraud_count + stats.safe_count}}

# Load ML model (trained by Main.py).
# The pickle contains the model, the transaction-type encoder and the feature list,
# so the web app uses exactly the same preprocessing as the training code.
with open('model_rf.pickle', 'rb') as f:
    bundle = pickle.load(f)

model = bundle['model']
type_encoder = bundle['type_encoder']
FEATURES = bundle['features']

@app.route('/')
def home():
    if 'username' in session:
        return render_template('index.html')
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if User.query.filter_by(username=username).first():
            return 'Username already exists!'

        # hashed_password = generate_password_hash(password, method='sha256')
        # hashed_password = generate_password_hash(password, method='sha256')
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return 'Invalid credentials!'
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))

    try:
        step = int(request.form['step'])
        type_val = request.form['type'].strip().upper().replace(' ', '_')
        amount = float(request.form['amount'])
        oldbalanceOrg = float(request.form['oldbalanceOrg'])
        newbalanceOrig = float(request.form['newbalanceOrig'])
        oldbalanceDest = float(request.form['oldbalanceDest'])
        newbalanceDest = float(request.form['newbalanceDest'])
        # nameOrig / nameDest are only identifiers, so they are not used for prediction.

        if type_val not in type_encoder.classes_:
            valid = ", ".join(type_encoder.classes_)
            return render_template('index.html',
                                   error=f"Invalid transaction type '{type_val}'. Use one of: {valid}")

        type_encoded = int(type_encoder.transform([type_val])[0])

        # Same engineered features that were used while training (Main.py):
        # a genuine transaction changes the balances by exactly the amount sent.
        errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg
        errorBalanceDest = oldbalanceDest + amount - newbalanceDest

        input_data = pd.DataFrame([[step, type_encoded, amount,
                                    oldbalanceOrg, newbalanceOrig,
                                    oldbalanceDest, newbalanceDest,
                                    errorBalanceOrig, errorBalanceDest]],
                                  columns=FEATURES)

        fraud_probability = float(model.predict_proba(input_data)[0][1])
        is_fraud = fraud_probability >= 0.5

        # Update the dashboard totals for this analysis
        stats = get_stats()
        if is_fraud:
            stats.fraud_count += 1
        else:
            stats.safe_count += 1
        db.session.commit()

        result = "Fraudulent Transaction ❌" if is_fraud else "Legitimate Transaction ✅"
        return render_template('index.html', prediction=result, is_fraud=is_fraud,
                               probability=round(fraud_probability * 100, 1))
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}")

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=False)
