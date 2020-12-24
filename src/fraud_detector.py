"""
Real-Time Fraud Detection System
ML-based anomaly detection for transactions
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetector:
    """Fraud Detection ML System"""
    
    def __init__(self, method='supervised'):
        self.method = method
        self.model = None
        self.scaler = StandardScaler()
        
    def load_data(self, filepath):
        """Load transaction data"""
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} transactions")
        return df
    
    def engineer_features(self, df):
        """Create fraud detection features"""
        logger.info("Engineering features...")
        
        data = df.copy()
        
        # Transaction features
        data['hour'] = pd.to_datetime(data['timestamp']).dt.hour
        data['day_of_week'] = pd.to_datetime(data['timestamp']).dt.dayofweek
        data['is_weekend'] = data['day_of_week'].isin([5, 6]).astype(int)
        data['is_night'] = data['hour'].between(22, 6).astype(int)
        
        # Amount features
        data['log_amount'] = np.log1p(data['amount'])
        data['amount_zscore'] = (data['amount'] - data['amount'].mean()) / data['amount'].std()
        
        # User aggregations
        user_stats = data.groupby('user_id')['amount'].agg(['mean', 'std', 'count'])
        data = data.merge(user_stats, on='user_id', suffixes=('', '_user'))
        data['amount_vs_user_avg'] = data['amount'] / (data['mean'] + 1)
        
        # Merchant features
        merchant_fraud_rate = data.groupby('merchant_id')['is_fraud'].mean()
        data = data.merge(merchant_fraud_rate, on='merchant_id', suffixes=('', '_merchant'))
        
        return data
    
    def train_supervised(self, X_train, y_train):
        """Train supervised model"""
        logger.info("Training supervised fraud detection model...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train)
        logger.info("Supervised model training completed")
    
    def train_unsupervised(self, X_train):
        """Train unsupervised anomaly detection"""
        logger.info("Training unsupervised anomaly detection...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.01,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled)
        logger.info("Unsupervised model training completed")
    
    def predict(self, X):
        """Predict fraud probability"""
        X_scaled = self.scaler.transform(X)
        
        if self.method == 'supervised':
            predictions = self.model.predict(X_scaled)
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            return predictions, probabilities
        else:
            # Isolation Forest returns -1 for anomalies, 1 for normal
            predictions = self.model.predict(X_scaled)
            predictions = (predictions == -1).astype(int)
            scores = self.model.score_samples(X_scaled)
            return predictions, -scores
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        logger.info("Evaluating model...")
        
        predictions, probabilities = self.predict(X_test)
        
        logger.info("\nConfusion Matrix:")
        logger.info(confusion_matrix(y_test, predictions))
        
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_test, predictions))
        
        return {
            'confusion_matrix': confusion_matrix(y_test, predictions).tolist(),
            'classification_report': classification_report(y_test, predictions, output_dict=True)
        }
    
    def get_feature_importance(self, feature_names):
        """Get feature importance for supervised models"""
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        return None
    
    def save_model(self, filepath):
        """Save trained model"""
        logger.info(f"Saving model to {filepath}")
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'method': self.method
        }, filepath)
    
    def load_model(self, filepath):
        """Load trained model"""
        logger.info(f"Loading model from {filepath}")
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.method = data['method']


def main():
    """Main training pipeline"""
    
    # Initialize detector
    detector = FraudDetector(method='supervised')
    
    # Load and prepare data
    df = detector.load_data('data/transactions.csv')
    df_features = detector.engineer_features(df)
    
    # Select features
    feature_cols = ['amount', 'hour', 'day_of_week', 'is_weekend', 
                    'is_night', 'log_amount', 'amount_zscore']
    X = df_features[feature_cols]
    y = df_features['is_fraud']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Fraud rate: {y_train.mean():.2%}")
    
    # Train
    detector.train_supervised(X_train, y_train)
    
    # Evaluate
    metrics = detector.evaluate(X_test, y_test)
    
    # Feature importance
    importance = detector.get_feature_importance(feature_cols)
    if importance is not None:
        logger.info(f"\nFeature Importance:\n{importance}")
    
    # Save model
    detector.save_model('models/fraud_detector.pkl')


if __name__ == "__main__":
    main()
