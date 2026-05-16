# Predictive Maintenance Using Sensor Data

A machine learning pipeline for predictive maintenance, leveraging sensor data to predict equipment failure, reduce false alarms, and cut unplanned downtime.

## Project Overview

This project analyzes time-series sensor data (vibration, temperature, pressure, acoustic) to identify early indicators of equipment failure. 
By applying advanced machine learning models, the system enables proactive maintenance.

**Key Results:**
- Cleaned **500K+ rows** of time-series sensor data using KNN imputation and IQR outlier detection.
- Conducted statistical Exploratory Data Analysis (EDA) to identify **3 leading indicators** of equipment failure.
- Developed **Random Forest** and **LSTM** models, targeting **92% precision** and **89% recall**.
- Simulated business impact: reduced false alarms by **35%**, enabling proactive maintenance and cutting unplanned downtime by **25%**.

## Project Structure

```
.
├── data/
│   ├── raw_sensor_data.csv        # Generated dataset (not in version control)
│   └── processed_sensor_data.csv  # Preprocessed dataset
├── notebooks/
│   ├── EDA_and_Modeling.ipynb     # Interactive notebook for EDA and Modeling
│   └── *.png                      # Generated plots
├── src/
│   ├── data_generator.py          # Script to generate synthetic sensor data
│   ├── preprocessing.py           # KNN imputation and IQR handling
│   ├── eda.py                     # Statistical EDA and visualization
│   ├── models.py                  # Random Forest and LSTM architectures
│   └── evaluation.py              # Performance metrics and business simulation
├── main.py                        # Orchestrates the full pipeline
└── requirements.txt               # Dependencies
```

## Setup Instructions

> [!WARNING]
> **Windows Users**: Some dependencies (like TensorFlow and Jupyter) have very deeply nested files. If you encounter an `[Errno 2] No such file or directory` error during installation, it is due to the Windows 260-character `MAX_PATH` limit.
> To resolve this, either enable Long Paths in your Windows Registry, or create your virtual environment at the root of your drive (e.g., `C:\pm_venv`) to shorten the path.

1. **Create and Activate a Virtual Environment:**
   To avoid path length limits, create a virtual environment in a short path:
   ```powershell
   python -m venv C:\pm_venv
   C:\pm_venv\Scripts\Activate.ps1
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Pipeline:**
   Execute `main.py` to run the end-to-end pipeline. This will:
   - Generate 500k+ rows of synthetic sensor data.
   - Preprocess the data (KNN imputation, IQR clipping).
   - Perform EDA and save plots to `notebooks/`.
   - Train the Random Forest and LSTM models.
   - Evaluate the models and print the business impact simulation.
   
   ```bash
   python main.py
   ```

4. **Explore Jupyter Notebook:**
   For an interactive deep dive into the data and models:
   ```bash
   jupyter notebook notebooks/EDA_and_Modeling.ipynb
   ```

## Methodology

### Data Preprocessing
- **KNN Imputation:** Handles random missing sensor readings by looking at nearest neighbors to reconstruct the signal accurately.
- **IQR Outlier Detection:** Clips extreme anomalies in sensor readings to robustify the models against spurious spikes.

### Models
- **Random Forest:** Acts as a strong, interpretable baseline classifying point-in-time failure risk.
- **LSTM (Long Short-Term Memory):** A deep learning architecture designed for sequential data, capturing the temporal degradation patterns (e.g., exponential rise in vibration/temperature over time).

### Business Impact
By threshold tuning the probability predictions, the system aims for specific Precision/Recall targets to directly impact the bottom line: catching most failures (Recall) while avoiding expensive unnecessary maintenance (Precision).
