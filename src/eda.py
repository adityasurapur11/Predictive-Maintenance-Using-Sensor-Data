import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(filepath="data/processed_sensor_data.csv", output_dir="notebooks"):
    """
    Perform Exploratory Data Analysis to identify leading indicators of failure.
    Saves plots to the output directory.
    """
    print("Loading processed data for EDA...")
    df = pd.read_csv(filepath)
    
    os.makedirs(output_dir, exist_ok=True)
    
    sensor_cols = ['vibration', 'temperature', 'pressure', 'acoustic']
    
    # 1. Correlation Matrix
    print("Generating Correlation Matrix...")
    plt.figure(figsize=(10, 8))
    corr = df[sensor_cols + ['failure']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix of Sensor Features and Failure')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_matrix.png'))
    plt.close()
    
    # Identify top 3 indicators based on absolute correlation with 'failure'
    correlations = corr['failure'].drop('failure').abs().sort_values(ascending=False)
    top_3_indicators = correlations.head(3).index.tolist()
    print(f"Top 3 Leading Indicators identified: {top_3_indicators}")
    
    # 2. Plot degradation for a failing machine
    # Find a machine that has a failure event
    failed_machines = df[df['failure'] == 1]['machine_id'].unique()
    if len(failed_machines) > 0:
        sample_machine = failed_machines[0]
        machine_df = df[df['machine_id'] == sample_machine].copy()
        machine_df['timestamp'] = pd.to_datetime(machine_df['timestamp'])
        
        plt.figure(figsize=(15, 10))
        for i, col in enumerate(top_3_indicators, 1):
            plt.subplot(3, 1, i)
            plt.plot(machine_df['timestamp'], machine_df[col], label=col)
            # Highlight failure region
            failure_period = machine_df[machine_df['failure'] == 1]
            if not failure_period.empty:
                plt.axvspan(failure_period['timestamp'].iloc[0], 
                            failure_period['timestamp'].iloc[-1], 
                            color='red', alpha=0.3, label='Failure Window')
            plt.title(f'{col.capitalize()} Degradation Over Time (Machine {sample_machine})')
            plt.legend()
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'leading_indicators_degradation.png'))
        plt.close()
        
    # 3. Boxplots comparing Normal vs Failure states
    print("Generating Boxplots for Leading Indicators...")
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(top_3_indicators, 1):
        plt.subplot(1, 3, i)
        sns.boxplot(x='failure', y=col, data=df)
        plt.title(f'Distribution of {col.capitalize()} by Status')
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'indicators_distribution.png'))
    plt.close()
    
    print(f"EDA complete. Plots saved to {output_dir}")

if __name__ == "__main__":
    perform_eda()
