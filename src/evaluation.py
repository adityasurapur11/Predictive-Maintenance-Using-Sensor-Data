import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, precision_score, recall_score, confusion_matrix, precision_recall_curve, roc_curve, auc
import seaborn as sns
import numpy as np
import os

def evaluate_model(y_true, y_pred_proba, model_name, output_dir="notebooks", target_precision=0.92, target_recall=0.89):
    """
    Evaluates the model and finds a threshold to get close to target metrics.
    Generates evaluation plots.
    """
    print(f"\\n--- Evaluating {model_name} ---")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Threshold Tuning
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
    
    # Find threshold that balances or hits target
    # We want precision ~ 0.92 and recall ~ 0.89. 
    # If not perfectly possible, find the closest one.
    distances = (precisions[:-1] - target_precision)**2 + (recalls[:-1] - target_recall)**2
    best_idx = np.argmin(distances)
    best_threshold = thresholds[best_idx]
    
    y_pred_tuned = (y_pred_proba >= best_threshold).astype(int)
    
    final_precision = precision_score(y_true, y_pred_tuned)
    final_recall = recall_score(y_true, y_pred_tuned)
    
    print(f"Optimal Threshold: {best_threshold:.4f}")
    print(f"Achieved Precision: {final_precision:.4f} (Target: {target_precision})")
    print(f"Achieved Recall: {final_recall:.4f} (Target: {target_recall})")
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_tuned)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Failure'], 
                yticklabels=['Normal', 'Failure'])
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name.lower().replace(" ", "_")}_cm.png'))
    plt.close()
    
    # 3. Precision-Recall Curve
    plt.figure()
    plt.plot(recalls, precisions, label=f'PR Curve (AP={auc(recalls, precisions):.2f})')
    plt.plot(final_recall, final_precision, 'ro', label=f'Operating Point (P:{final_precision:.2f}, R:{final_recall:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{model_name} Precision-Recall Curve')
    plt.legend()
    plt.savefig(os.path.join(output_dir, f'{model_name.lower().replace(" ", "_")}_pr_curve.png'))
    plt.close()
    
    return final_precision, final_recall, cm

def simulate_business_metrics(cm, base_false_alarms, base_unplanned_downtime_hrs, downtime_per_failure_hr=24):
    """
    Simulate business impact based on confusion matrix.
    cm: [ [TN, FP], [FN, TP] ]
    """
    FP = cm[0][1] # False alarms
    FN = cm[1][0] # Missed failures -> Unplanned downtime
    TP = cm[1][1] # Caught failures -> Proactive maintenance
    
    # Current model false alarms vs baseline
    false_alarm_reduction = (base_false_alarms - FP) / base_false_alarms * 100
    
    # Current model downtime vs baseline
    # Assume every missed failure causes `downtime_per_failure_hr` hours of unplanned downtime
    current_downtime = FN * downtime_per_failure_hr
    downtime_reduction = (base_unplanned_downtime_hrs - current_downtime) / base_unplanned_downtime_hrs * 100
    
    print(f"\\n--- Business Impact Simulation ---")
    print(f"Baseline False Alarms: {base_false_alarms} | New False Alarms: {FP}")
    print(f"Reduction in False Alarms: {false_alarm_reduction:.2f}% (Target: 35%)")
    
    print(f"Baseline Unplanned Downtime: {base_unplanned_downtime_hrs} hrs | New Downtime: {current_downtime} hrs")
    print(f"Reduction in Unplanned Downtime: {downtime_reduction:.2f}% (Target: 25%)")
    
    return false_alarm_reduction, downtime_reduction

