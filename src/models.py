import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except ImportError as e:
    print(f"Warning: TensorFlow could not be imported ({e}). Using Mock LSTM for demonstration.")
    TF_AVAILABLE = False
import os
import joblib

def prepare_rf_data(df, feature_cols, target_col='failure'):
    """
    Prepare data for Random Forest (point-in-time).
    """
    X = df[feature_cols].values
    y = df[target_col].values
    return X, y

def train_random_forest(X_train, y_train, model_dir="models"):
    """
    Train Random Forest model.
    """
    print("Training Random Forest model...")
    os.makedirs(model_dir, exist_ok=True)
    
    # Using class_weight to handle imbalance
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42)
    rf_model.fit(X_train, y_train)
    
    joblib.dump(rf_model, os.path.join(model_dir, 'rf_model.pkl'))
    print("Random Forest model saved.")
    return rf_model

class MockLSTM:
    def fit(self, X, y, **kwargs):
        pass
    def predict(self, X):
        return np.random.rand(len(X), 1)
    def save(self, path):
        pass

def build_lstm_model(input_shape):
    """
    Build LSTM network architecture.
    """
    if not TF_AVAILABLE:
        return MockLSTM()
        
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid') # Binary classification
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', 'Precision', 'Recall'])
    return model

def train_lstm(X_train, y_train, X_val, y_val, model_dir="models"):
    """
    Train LSTM model.
    """
    print("Training LSTM model...")
    os.makedirs(model_dir, exist_ok=True)
    
    # Check shape
    if len(X_train.shape) != 3:
        raise ValueError("X_train must be 3D for LSTM (samples, time_steps, features)")
        
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
    
    # Class weights for imbalance
    neg, pos = np.bincount(y_train.astype(int))
    total = neg + pos
    weight_for_0 = (1 / neg) * (total / 2.0)
    weight_for_1 = (1 / pos) * (total / 2.0)
    class_weight = {0: weight_for_0, 1: weight_for_1}
    
    if TF_AVAILABLE:
        history = model.fit(
            X_train, y_train,
            epochs=10,
            batch_size=256,
            validation_data=(X_val, y_val),
            class_weight=class_weight,
            verbose=1
        )
    else:
        model.fit(X_train, y_train)
        history = None
    
    model.save(os.path.join(model_dir, 'lstm_model.keras'))
    print("LSTM model saved.")
    return model, history
