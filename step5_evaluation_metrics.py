"""
Step 5 - Model Evaluation Metrics
Sign Language Digits Dataset Model Evaluation

This script provides comprehensive evaluation metrics for the trained models including:
- Confusion Matrix
- Accuracy, Precision, Recall, F1-score
- ROC curves and AUC scores
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf

class ModelEvaluator:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        self.models = {}
        self.predictions = {}
        
    def load_preprocessed_data(self):
        """Load preprocessed data from pickle file"""
        print("Loading preprocessed data...")
        
        with open(self.preprocessed_data_path, 'rb') as f:
            data = pickle.load(f)
        
        self.X_test = data['X_test']
        self.y_test_onehot = data['y_test_onehot']
        self.y_test_int = data['y_test_int']
        
        print(f"✓ Data loaded successfully!")
        print(f"Test set: {self.X_test.shape}")
        print(f"Test labels shape: {self.y_test_onehot.shape}")
    
    def load_model(self, model_path, model_name):
        """Load a trained model"""
        print(f"Loading model: {model_name}")
        
        try:
            model = tf.keras.models.load_model(model_path)
            self.models[model_name] = model
            print(f"✓ Model {model_name} loaded successfully!")
            return model
        except Exception as e:
            print(f"Error loading model {model_name}: {str(e)}")
            return None
    
    def get_predictions(self, model_name):
        """Get predictions for a specific model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found!")
            return None
        
        model = self.models[model_name]
        
        # Get predictions
        y_pred_proba = model.predict(self.X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        self.predictions[model_name] = {
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        return y_pred, y_pred_proba
    
    def plot_confusion_matrix(self, model_name, figsize=(10, 8)):
        """Plot confusion matrix for a specific model"""
        if model_name not in self.predictions:
            self.get_predictions(model_name)
        
        y_pred = self.predictions[model_name]['y_pred']
        
        # Calculate confusion matrix
        cm = confusion_matrix(self.y_test_int, y_pred)
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[f'Digit {i}' for i in range(10)],
                   yticklabels=[f'Digit {i}' for i in range(10)])
        
        plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add accuracy annotation
        accuracy = accuracy_score(self.y_test_int, y_pred)
        plt.figtext(0.02, 0.02, f'Overall Accuracy: {accuracy:.4f}', 
                   fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'step5_confusion_matrix_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def calculate_metrics(self, model_name):
        """Calculate comprehensive metrics for a specific model"""
        if model_name not in self.predictions:
            self.get_predictions(model_name)
        
        y_pred = self.predictions[model_name]['y_pred']
        y_pred_proba = self.predictions[model_name]['y_pred_proba']
        
        # Basic metrics
        accuracy = accuracy_score(self.y_test_int, y_pred)
        
        # Per-class metrics
        precision_per_class = precision_score(self.y_test_int, y_pred, average=None)
        recall_per_class = recall_score(self.y_test_int, y_pred, average=None)
        f1_per_class = f1_score(self.y_test_int, y_pred, average=None)
        
        # Macro and micro averages
        precision_macro = precision_score(self.y_test_int, y_pred, average='macro')
        precision_micro = precision_score(self.y_test_int, y_pred, average='micro')
        
        recall_macro = recall_score(self.y_test_int, y_pred, average='macro')
        recall_micro = recall_score(self.y_test_int, y_pred, average='micro')
        
        f1_macro = f1_score(self.y_test_int, y_pred, average='macro')
        f1_micro = f1_score(self.y_test_int, y_pred, average='micro')
        
        # AUC scores
        try:
            auc_macro = roc_auc_score(self.y_test_onehot, y_pred_proba, average='macro', multi_class='ovr')
            auc_micro = roc_auc_score(self.y_test_onehot, y_pred_proba, average='micro', multi_class='ovr')
        except:
            auc_macro = 0.0
            auc_micro = 0.0
        
        metrics = {
            'accuracy': accuracy,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'precision_macro': precision_macro,
            'precision_micro': precision_micro,
            'recall_macro': recall_macro,
            'recall_micro': recall_micro,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'auc_macro': auc_macro,
            'auc_micro': auc_micro
        }
        
        return metrics
    
    def print_classification_report(self, model_name):
        """Print detailed classification report"""
        if model_name not in self.predictions:
            self.get_predictions(model_name)
        
        y_pred = self.predictions[model_name]['y_pred']
        
        print(f"\nClassification Report - {model_name}")
        print("=" * 60)
        
        target_names = [f'Digit {i}' for i in range(10)]
        report = classification_report(self.y_test_int, y_pred, 
                                     target_names=target_names,
                                     digits=4)
        print(report)
        
        return report
    
    def plot_metrics_comparison(self, metrics_dict):
        """Plot metrics comparison between models"""
        if len(metrics_dict) < 2:
            print("Need at least 2 models for comparison!")
            return
        
        model_names = list(metrics_dict.keys())
        
        # Prepare data for plotting
        metrics_names = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1 (Macro)', 'AUC (Macro)']
        
        data = []
        for model_name in model_names:
            metrics = metrics_dict[model_name]
            data.append([
                metrics['accuracy'],
                metrics['precision_macro'],
                metrics['recall_macro'],
                metrics['f1_macro'],
                metrics['auc_macro']
            ])
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        x = np.arange(len(metrics_names))
        width = 0.35
        
        for i, model_name in enumerate(model_names):
            ax1.bar(x + i*width, data[i], width, label=model_name, alpha=0.8)
        
        ax1.set_xlabel('Metrics')
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x + width/2)
        ax1.set_xticklabels(metrics_names, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Radar plot for better visualization
        angles = np.linspace(0, 2*np.pi, len(metrics_names), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        ax2 = plt.subplot(122, projection='polar')
        
        colors = ['blue', 'red', 'green', 'orange']
        for i, model_name in enumerate(model_names):
            values = data[i] + [data[i][0]]  # Complete the circle
            ax2.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i % len(colors)])
            ax2.fill(angles, values, alpha=0.25, color=colors[i % len(colors)])
        
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics_names)
        ax2.set_ylim(0, 1)
        ax2.set_title('Model Performance Radar Chart')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('step5_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, model_name, plot_per_class=True):
        """Plot ROC curves"""
        if model_name not in self.predictions:
            self.get_predictions(model_name)
        
        y_pred_proba = self.predictions[model_name]['y_pred_proba']
        
        # Binarize the test labels for ROC calculation
        y_test_binarized = label_binarize(self.y_test_int, classes=list(range(10)))
        
        if plot_per_class:
            # Plot ROC curve for each class
            fig, axes = plt.subplots(2, 5, figsize=(20, 8))
            axes = axes.ravel()
            
            for i in range(10):
                fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                axes[i].plot(fpr, tpr, color='darkorange', lw=2,
                           label=f'ROC curve (AUC = {roc_auc:.3f})')
                axes[i].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                axes[i].set_xlim([0.0, 1.0])
                axes[i].set_ylim([0.0, 1.05])
                axes[i].set_xlabel('False Positive Rate')
                axes[i].set_ylabel('True Positive Rate')
                axes[i].set_title(f'ROC Curve - Digit {i}')
                axes[i].legend(loc="lower right")
                axes[i].grid(True, alpha=0.3)
            
            plt.suptitle(f'ROC Curves per Class - {model_name}', fontsize=16)
            plt.tight_layout()
            plt.savefig(f'step5_roc_per_class_{model_name.lower().replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
        
        # Plot macro-average ROC curve
        plt.figure(figsize=(8, 6))
        
        # Calculate macro-average ROC
        all_fpr = np.unique(np.concatenate([roc_curve(y_test_binarized[:, i], y_pred_proba[:, i])[0] 
                                          for i in range(10)]))
        
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(10):
            fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_pred_proba[:, i])
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        
        mean_tpr /= 10
        
        mean_auc = auc(all_fpr, mean_tpr)
        
        plt.plot(all_fpr, mean_tpr, color='navy', linestyle='-', linewidth=2,
                label=f'Macro-average ROC (AUC = {mean_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Macro-Average ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'step5_roc_macro_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        return mean_auc
    
    def create_per_class_metrics_table(self, metrics_dict):
        """Create detailed per-class metrics table"""
        model_names = list(metrics_dict.keys())
        
        # Create DataFrame for per-class metrics
        rows = []
        for digit in range(10):
            for model_name in model_names:
                metrics = metrics_dict[model_name]
                rows.append({
                    'Digit': digit,
                    'Model': model_name,
                    'Precision': metrics['precision_per_class'][digit],
                    'Recall': metrics['recall_per_class'][digit],
                    'F1-Score': metrics['f1_per_class'][digit]
                })
        
        df_per_class = pd.DataFrame(rows)
        
        # Pivot for better visualization
        pivot_precision = df_per_class.pivot(index='Digit', columns='Model', values='Precision')
        pivot_recall = df_per_class.pivot(index='Digit', columns='Model', values='Recall')
        pivot_f1 = df_per_class.pivot(index='Digit', columns='Model', values='F1-Score')
        
        # Plot heatmaps
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        sns.heatmap(pivot_precision, annot=True, fmt='.3f', cmap='Blues', ax=axes[0])
        axes[0].set_title('Precision per Digit')
        
        sns.heatmap(pivot_recall, annot=True, fmt='.3f', cmap='Greens', ax=axes[1])
        axes[1].set_title('Recall per Digit')
        
        sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='Reds', ax=axes[2])
        axes[2].set_title('F1-Score per Digit')
        
        plt.tight_layout()
        plt.savefig('step5_per_class_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df_per_class

def main():
    print("Step 5 - Model Evaluation Metrics")
    print("=" * 50)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load models (you might need to adjust paths based on what was actually saved)
    models_to_evaluate = []
    
    # Try to load baseline model
    if os.path.exists('baseline_cnn_model.h5'):
        evaluator.load_model('baseline_cnn_model.h5', 'Baseline CNN')
        models_to_evaluate.append('Baseline CNN')
    
    # Try to load augmented models
    if os.path.exists('model_normal.h5'):
        evaluator.load_model('model_normal.h5', 'Normal Model')
        models_to_evaluate.append('Normal Model')
    
    if os.path.exists('model_augmented.h5'):
        evaluator.load_model('model_augmented.h5', 'Augmented Model')
        models_to_evaluate.append('Augmented Model')
    
    if not models_to_evaluate:
        print("No trained models found! Please run previous steps first.")
        return
    
    # Evaluate each model
    all_metrics = {}
    
    for model_name in models_to_evaluate:
        print(f"\nEvaluating {model_name}...")
        print("-" * 40)
        
        # Get predictions
        evaluator.get_predictions(model_name)
        
        # Plot confusion matrix
        evaluator.plot_confusion_matrix(model_name)
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics(model_name)
        all_metrics[model_name] = metrics
        
        # Print classification report
        evaluator.print_classification_report(model_name)
        
        # Plot ROC curves
        evaluator.plot_roc_curves(model_name, plot_per_class=True)
    
    # Compare models if multiple are available
    if len(all_metrics) > 1:
        evaluator.plot_metrics_comparison(all_metrics)
        evaluator.create_per_class_metrics_table(all_metrics)
    
    # Save comprehensive results
    print("\nSaving comprehensive results to step5_results.txt...")
    with open('step5_results.txt', 'w') as f:
        f.write("Step 5 - Model Evaluation Metrics Results\n")
        f.write("=" * 50 + "\n\n")
        
        for model_name, metrics in all_metrics.items():
            f.write(f"{model_name} Results:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"Precision (Macro): {metrics['precision_macro']:.4f}\n")
            f.write(f"Precision (Micro): {metrics['precision_micro']:.4f}\n")
            f.write(f"Recall (Macro): {metrics['recall_macro']:.4f}\n")
            f.write(f"Recall (Micro): {metrics['recall_micro']:.4f}\n")
            f.write(f"F1-Score (Macro): {metrics['f1_macro']:.4f}\n")
            f.write(f"F1-Score (Micro): {metrics['f1_micro']:.4f}\n")
            f.write(f"AUC (Macro): {metrics['auc_macro']:.4f}\n")
            f.write(f"AUC (Micro): {metrics['auc_micro']:.4f}\n\n")
            
            f.write("Per-Class Metrics:\n")
            for i in range(10):
                f.write(f"  Digit {i}: Precision={metrics['precision_per_class'][i]:.4f}, "
                       f"Recall={metrics['recall_per_class'][i]:.4f}, "
                       f"F1={metrics['f1_per_class'][i]:.4f}\n")
            f.write("\n")
    
    print("✓ Step 5 completed successfully!")
    print("Results saved to: step5_results.txt")
    print("Plots saved with step5_* prefix")
    
    return evaluator, all_metrics

if __name__ == "__main__":
    evaluator, all_metrics = main()