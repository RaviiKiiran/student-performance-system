from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__, static_folder='.')
CORS(app)

# Serve web UI
@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

# Load dataset
df = pd.read_csv('D:/projects/student-performance-system/student_data.csv')

# Handle missing values
df.fillna(df.mean(), inplace=True)

# Features and target
X = df[['attendance', 'study_hours', 'prior_scores']]
y = df['final_score']

# Normalization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model training
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
cv_score = cross_val_score(model, X_scaled, y, cv=5, scoring='r2').mean()

# API: Predict
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    attendance = float(data['attendance'])
    study_hours = float(data['study_hours'])
    prior_scores = float(data['prior_scores'])

    features = np.array([[attendance, study_hours, prior_scores]])
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]

    return jsonify({'predicted_score': round(prediction, 2)})

# API: Metrics
@app.route('/metrics', methods=['GET'])
def metrics():
    return jsonify({
        'MSE': round(mse, 2),
        'R2 Score': round(r2, 2),
        'Cross Validation Score': round(cv_score, 2)
    })

if __name__ == '__main__':
    app.run(debug=True)