import os
import secrets
import pandas as pd
import numpy as np
import joblib
import io
import base64
import matplotlib
matplotlib.use('Agg') # Fix for main thread error
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import lime
import lime.lime_tabular
import warnings

# Suppress sklearn/LIME warnings
warnings.filterwarnings('ignore')

# Initialize App
app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(16)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Database Setup
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- Database Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

# --- Model Loading ---
MODEL_PATH = 'stacking_obesity_model.pkl'
SCALER_PATH = 'scaler.pkl'
TARGET_ENC_PATH = 'target_encoder.pkl'
FEAT_ENC_PATH = 'feature_encoders.pkl'

# Load artifacts if they exist
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    target_encoder = joblib.load(TARGET_ENC_PATH)
    feature_encoders = joblib.load(FEAT_ENC_PATH)
    
    # Re-create feature structures for LIME
    feature_names = ['Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight', 
                     'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 
                     'CALC', 'MTRANS']
    categorical_cols = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 
                        'SMOKE', 'SCC', 'CALC', 'MTRANS']
    
    categorical_names = {}
    for i, col in enumerate(feature_names):
        if col in categorical_cols:
            categorical_names[i] = feature_encoders[col].classes_

    print("AI Models loaded successfully.")
except Exception as e:
    print(f"WARNING: Models not found or error loading ({e}). Prediction will fail.")
    model = None

# --- Helper Functions ---
def get_lime_explanation(data_row_df):
    """Generates a LIME explanation plot as a base64 string"""
    try:
        # Create a dummy training set for LIME initialization (Required by LIME)
        # In production, load a saved representative sample of X_train
        dummy_train = np.zeros((10, 16)) 
        
        categorical_features_indices = [0, 4, 5, 8, 9, 11, 14, 15] # Indices based on feature_names order

        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=dummy_train, 
            feature_names=list(data_row_df.columns),
            class_names=target_encoder.classes_,
            categorical_features=categorical_features_indices,
            categorical_names=categorical_names,
            mode='classification'
        )

        # Preprocess input for model
        processed_data = data_row_df.copy()
        
        # Encode Categoricals
        for col, le in feature_encoders.items():
            val = processed_data[col].values[0]
            if val not in le.classes_:
                processed_data[col] = 0 
            else:
                processed_data[col] = le.transform([val])[0]
        
        # Scale Numericals
        num_cols = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
        processed_data[num_cols] = scaler.transform(processed_data[num_cols])
        
        data_array = processed_data.values[0]

        # Generate Explanation
        exp = explainer.explain_instance(
            data_row=data_array,
            predict_fn=model.predict_proba,
            num_features=10,
            top_labels=1
        )
        
        # Plot
        # FIX: Explicitly use top_labels[0] to avoid KeyError: 1
        fig = exp.as_pyplot_figure(label=exp.top_labels[0])
        plt.tight_layout()
        
        # Save to Base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return image_base64, target_encoder.inverse_transform([model.predict([data_array])[0]])[0]
        
    except Exception as e:
        print(f"LIME Error: {e}")
        return None, "Error"

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Routes ---

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            if user.is_admin:
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('predict'))
        flash('Invalid Credentials', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        
        # FIX: Removed method='sha256' to use default secure hash
        hashed_pw = generate_password_hash(password)
        new_user = User(username=username, password=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration Successful! Please Login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('landing'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        if not model:
            flash("Model not loaded on server.", "error")
            return redirect(url_for('predict'))

        # Extract Form Data
        form_data = {
            'Gender': request.form['Gender'],
            'Age': float(request.form['Age']),
            'Height': float(request.form['Height']),
            'Weight': float(request.form['Weight']),
            'family_history_with_overweight': request.form['family_history'],
            'FAVC': request.form['FAVC'],
            'FCVC': float(request.form['FCVC']),
            'NCP': float(request.form['NCP']),
            'CAEC': request.form['CAEC'],
            'SMOKE': request.form['SMOKE'],
            'CH2O': float(request.form['CH2O']),
            'SCC': request.form['SCC'],
            'FAF': float(request.form['FAF']),
            'TUE': float(request.form['TUE']),
            'CALC': request.form['CALC'],
            'MTRANS': request.form['MTRANS']
        }
        
        df_input = pd.DataFrame([form_data])
        
        # Get LIME Explanation and Prediction
        lime_img, prediction = get_lime_explanation(df_input)
        
        return render_template('result.html', prediction=prediction, lime_image=lime_img)
        
    return render_template('predict.html')

@app.route('/analytics')
@login_required
def analytics():
    # In a real app, generate these dynamically or serve saved files
    # Assuming the user saved the images to static/graphs/
    graphs = [
        {'title': 'Confusion Matrix', 'src': 'graphs/confusion_matrix.png', 'desc': 'Performance across all obesity classes.'},
        {'title': 'ROC Curve', 'src': 'graphs/roc_curve.png', 'desc': 'Trade-off between true positives and false positives.'},
        {'title': 'Feature Importance', 'src': 'graphs/feature_importance.png', 'desc': 'Which factors contributed most to the model.'}
    ]
    return render_template('analytics.html', graphs=graphs)

@app.route('/paper')
def paper():
    return render_template('paper.html')

@app.route('/admin', methods=['GET', 'POST'])
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash("Access Denied", "error")
        return redirect(url_for('landing'))
    
    users = User.query.all()
    
    if request.method == 'POST':
        # Simple Delete Logic
        user_id = request.form.get('delete_user_id')
        if user_id:
            user_to_delete = User.query.get(user_id)
            if user_to_delete and user_to_delete.username != 'admin': # Protect admin
                db.session.delete(user_to_delete)
                db.session.commit()
                flash(f"User {user_to_delete.username} deleted.", "success")
            return redirect(url_for('admin_dashboard'))

    return render_template('admin_dashboard.html', users=users)

if __name__ == '__main__':
    print("Starting Flask application...")
    # Create Database and Admin User on first run
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', password=generate_password_hash('admin123'), is_admin=True)
            db.session.add(admin)
            db.session.commit()
    
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)