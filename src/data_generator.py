import pandas as pd
import numpy as np
import os

def generate_sensor_data(num_machines=550, steps_per_machine=1000, output_path="data/raw_sensor_data.csv"):
    """
    Generates synthetic time-series sensor data.
    Features:
    - machine_id
    - timestamp
    - vibration
    - temperature
    - pressure
    - acoustic
    - failure (target variable)
    
    Simulates degradation leading to failure for a subset of machines.
    Injects missing values and outliers for preprocessing steps.
    """
    print(f"Generating data for {num_machines} machines with {steps_per_machine} steps each...")
    np.random.seed(42)
    
    data = []
    
    for machine_id in range(1, num_machines + 1):
        # Determine if this machine will fail during the window
        will_fail = np.random.rand() > 0.5
        
        # Base sensor values
        vibration_base = np.random.normal(2.5, 0.5)
        temp_base = np.random.normal(65, 5)
        pressure_base = np.random.normal(120, 10)
        acoustic_base = np.random.normal(50, 8)
        
        # Degradation starts at some point if it fails
        if will_fail:
            fail_step = np.random.randint(int(steps_per_machine * 0.5), steps_per_machine)
            degrad_start = fail_step - np.random.randint(50, 200) # 50 to 200 steps of degradation
            degrad_start = max(0, degrad_start)
        else:
            fail_step = steps_per_machine + 100
            degrad_start = fail_step
            
        timestamps = pd.date_range(start="2023-01-01", periods=steps_per_machine, freq='h')
        
        vibration = vibration_base + np.random.normal(0, 0.2, steps_per_machine)
        temperature = temp_base + np.random.normal(0, 2, steps_per_machine)
        pressure = pressure_base + np.random.normal(0, 3, steps_per_machine)
        acoustic = acoustic_base + np.random.normal(0, 3, steps_per_machine)
        
        # Apply degradation
        if will_fail:
            degrad_length = fail_step - degrad_start
            if degrad_length > 0:
                # Exponential increase in vibration and temperature
                degrad_factor = np.exp(np.linspace(0, 2, degrad_length))
                vibration[degrad_start:fail_step] += (degrad_factor * 0.5)
                temperature[degrad_start:fail_step] += (degrad_factor * 2)
                # Acoustic increases, pressure drops
                acoustic[degrad_start:fail_step] += (degrad_factor * 1.5)
                pressure[degrad_start:fail_step] -= (degrad_factor * 2)
                
                # After failure, values drop to 0 or go crazy, but we usually predict up to failure.
                # Let's cap the data at fail_step for simplicity, or just let it flatline.
                # We will label the last 24 hours (24 steps) before fail_step as 'failure' condition = 1
                
        failure_labels = np.zeros(steps_per_machine)
        if will_fail:
            failure_labels[max(0, fail_step - 24):fail_step] = 1
            # Data after failure is irrelevant or maintenance happens
            # we can truncate or leave as 0 (repaired)
            vibration[fail_step:] = vibration_base + np.random.normal(0, 0.2, steps_per_machine - fail_step)
            temperature[fail_step:] = temp_base + np.random.normal(0, 2, steps_per_machine - fail_step)
            pressure[fail_step:] = pressure_base + np.random.normal(0, 3, steps_per_machine - fail_step)
            acoustic[fail_step:] = acoustic_base + np.random.normal(0, 3, steps_per_machine - fail_step)
            
        
        # Combine
        machine_data = pd.DataFrame({
            'machine_id': machine_id,
            'timestamp': timestamps,
            'vibration': vibration,
            'temperature': temperature,
            'pressure': pressure,
            'acoustic': acoustic,
            'failure': failure_labels
        })
        
        data.append(machine_data)
        
    df = pd.concat(data, ignore_index=True)
    
    print(f"Generated {len(df)} rows of data.")
    
    # Inject missing values (approx 5%)
    print("Injecting missing values...")
    cols_to_null = ['vibration', 'temperature', 'pressure', 'acoustic']
    for col in cols_to_null:
        mask = np.random.rand(len(df)) < 0.05
        df.loc[mask, col] = np.nan
        
    # Inject outliers (approx 2%)
    print("Injecting outliers...")
    for col in cols_to_null:
        mask = np.random.rand(len(df)) < 0.02
        # Random high/low multipliers
        df.loc[mask, col] = df.loc[mask, col] * np.random.choice([0.1, 5.0], size=mask.sum())

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")

if __name__ == "__main__":
    generate_sensor_data()
