import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

def clip_outliers_iqr(df, columns):
    """
    Detect and clip outliers using the IQR method.
    """
    print("Clipping outliers using IQR method...")
    df_clean = df.copy()
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Clip values to bounds
        df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
    return df_clean

def impute_missing_knn(df, columns, n_neighbors=5):
    """
    Impute missing values using KNNImputer.
    Since dataset is large, we process it per machine to save memory and time,
    as temporal correlation exists within the same machine.
    """
    print("Imputing missing values using KNNImputer...")
    df_imputed = df.copy()
    
    # Process per machine for efficiency
    machine_ids = df_imputed['machine_id'].unique()
    imputer = KNNImputer(n_neighbors=n_neighbors)
    
    for m_id in tqdm(machine_ids, desc="Imputing per machine"):
        mask = df_imputed['machine_id'] == m_id
        if df_imputed.loc[mask, columns].isnull().values.any():
            imputed_vals = imputer.fit_transform(df_imputed.loc[mask, columns])
            df_imputed.loc[mask, columns] = imputed_vals
            
    return df_imputed

def preprocess_data(filepath="data/raw_sensor_data.csv", output_path="data/processed_sensor_data.csv"):
    df = pd.read_csv(filepath)
    
    sensor_cols = ['vibration', 'temperature', 'pressure', 'acoustic']
    
    # 1. Outlier Handling (Do this before imputation or after? Usually before or after is fine, 
    # but clipping ignores NaNs automatically in pandas)
    df = clip_outliers_iqr(df, sensor_cols)
    
    # 2. KNN Imputation
    df = impute_missing_knn(df, sensor_cols)
    
    # Save processed data
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    return df

def create_sequences(df, seq_length=12, feature_cols=None, target_col='failure'):
    """
    Create sequences for LSTM model.
    """
    if feature_cols is None:
        feature_cols = ['vibration', 'temperature', 'pressure', 'acoustic']
        
    X = []
    y = []
    
    # Group by machine to not cross machine boundaries
    for _, group in df.groupby('machine_id'):
        data = group[feature_cols].values
        labels = group[target_col].values
        
        for i in range(len(data) - seq_length):
            X.append(data[i:(i + seq_length)])
            y.append(labels[i + seq_length]) # Predict failure at the end of the sequence
            
    return np.array(X), np.array(y)

if __name__ == "__main__":
    preprocess_data()
