"""
Real-Time Fraud Detection API
Flask API for real-time fraud scoring
"""

from flask import Flask, request, jsonify
import pandas as pd
import joblib
import redis
import json
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
model_data = joblib.load('models/fraud_detector.pkl')
model = model_data['model']
scaler = model_data['scaler']

# Redis connection for caching
redis_client = redis.Redis(host='localhost', port=6379, db=0)


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'}), 200


@app.route('/predict', methods=['POST'])
def predict():
    """Predict fraud probability for a transaction"""
    try:
        # Get transaction data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['amount', 'hour', 'day_of_week']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        # Create DataFrame
        df = pd.DataFrame([data])
        
        # Feature engineering
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_night'] = df['hour'].between(22, 6).astype(int)
        df['log_amount'] = pd.np.log1p(df['amount'])
        
        # Select features
        feature_cols = ['amount', 'hour', 'day_of_week', 'is_weekend', 
                       'is_night', 'log_amount']
        X = df[feature_cols]
        
        # Scale and predict
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        
        # Determine risk level
        if probability < 0.3:
            risk_level = 'LOW'
        elif probability < 0.7:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'HIGH'
        
        # Cache result
        transaction_id = data.get('transaction_id', 'unknown')
        result = {
            'transaction_id': transaction_id,
            'is_fraud': int(prediction),
            'fraud_probability': float(probability),
            'risk_level': risk_level
        }
        
        redis_client.setex(
            f"fraud:{transaction_id}",
            3600,  # 1 hour TTL
            json.dumps(result)
        )
        
        logger.info(f"Prediction: {result}")
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction for multiple transactions"""
    try:
        data = request.get_json()
        transactions = data.get('transactions', [])
        
        if not transactions:
            return jsonify({'error': 'No transactions provided'}), 400
        
        results = []
        for txn in transactions:
            # Reuse single prediction logic
            response = predict_single(txn)
            results.append(response)
        
        return jsonify({'predictions': results}), 200
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


def predict_single(data):
    """Helper function for single prediction"""
    df = pd.DataFrame([data])
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_night'] = df['hour'].between(22, 6).astype(int)
    df['log_amount'] = pd.np.log1p(df['amount'])
    
    feature_cols = ['amount', 'hour', 'day_of_week', 'is_weekend', 
                   'is_night', 'log_amount']
    X = df[feature_cols]
    X_scaled = scaler.transform(X)
    
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]
    
    return {
        'transaction_id': data.get('transaction_id'),
        'is_fraud': int(prediction),
        'fraud_probability': float(probability)
    }


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
