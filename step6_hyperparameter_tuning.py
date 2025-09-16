"""
Step 6 - Hyperparameter Variation
Sign Language Digits Dataset Hyperparameter Experimentation

This script experiments with different hyperparameters and records
performance metrics for comparison.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
import itertools
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import seaborn as sns

class HyperparameterTuner:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        self.results = []
        
    def load_preprocessed_data(self):
        """Load preprocessed data from pickle file"""
        print("Loading preprocessed data...")
        
        with open(self.preprocessed_data_path, 'rb') as f:
            data = pickle.load(f)
        
        self.X_train = data['X_train']
        self.X_val = data['X_val']
        self.X_test = data['X_test']
        self.y_train_onehot = data['y_train_onehot']
        self.y_val_onehot = data['y_val_onehot']
        self.y_test_onehot = data['y_test_onehot']
        self.y_test_int = data['y_test_int']
        
        print(f"✓ Data loaded successfully!")
        print(f"Training set: {self.X_train.shape}")
        print(f"Validation set: {self.X_val.shape}")
        print(f"Test set: {self.X_test.shape}")
    
    def create_model(self, input_shape=(64, 64, 3), dropout_rate=0.5, l2_reg=0.0):
        """Create CNN model with specified hyperparameters"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape,
                   kernel_regularizer=l2(l2_reg) if l2_reg > 0 else None),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Conv2D(64, (3, 3), activation='relu',
                   kernel_regularizer=l2(l2_reg) if l2_reg > 0 else None),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Conv2D(128, (3, 3), activation='relu',
                   kernel_regularizer=l2(l2_reg) if l2_reg > 0 else None),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Flatten(),
            Dense(128, activation='relu',
                  kernel_regularizer=l2(l2_reg) if l2_reg > 0 else None),
            Dropout(dropout_rate),
            Dense(10, activation='softmax')
        ])
        
        return model
    
    def train_and_evaluate(self, batch_size=32, learning_rate=0.001, epochs=20, 
                          dropout_rate=0.5, patience=5, l2_reg=0.0):
        """Train model with specific hyperparameters and return metrics"""
        print(f"Training with: batch_size={batch_size}, lr={learning_rate}, "
              f"epochs={epochs}, dropout={dropout_rate}, patience={patience}, l2={l2_reg}")
        
        # Create model
        model = self.create_model(dropout_rate=dropout_rate, l2_reg=l2_reg)
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Create callbacks
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=0
        )
        
        # Train model
        try:
            history = model.fit(
                self.X_train, self.y_train_onehot,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(self.X_val, self.y_val_onehot),
                callbacks=[early_stopping],
                verbose=0
            )
            
            # Evaluate on test set
            test_loss, test_accuracy = model.evaluate(self.X_test, self.y_test_onehot, verbose=0)
            
            # Get predictions for additional metrics
            y_pred_proba = model.predict(self.X_test, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            
            # Calculate additional metrics
            precision = precision_score(self.y_test_int, y_pred, average='macro')
            recall = recall_score(self.y_test_int, y_pred, average='macro')
            
            try:
                auc = roc_auc_score(self.y_test_onehot, y_pred_proba, average='macro', multi_class='ovr')
            except:
                auc = 0.0
            
            # Training metrics
            final_train_acc = history.history['accuracy'][-1] if history.history['accuracy'] else 0
            final_val_acc = history.history['val_accuracy'][-1] if history.history['val_accuracy'] else 0
            epochs_trained = len(history.history['accuracy']) if history.history['accuracy'] else 0
            
            metrics = {
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'epochs_scheduled': epochs,
                'epochs_trained': epochs_trained,
                'dropout_rate': dropout_rate,
                'patience': patience,
                'l2_reg': l2_reg,
                'test_loss': test_loss,
                'test_accuracy': test_accuracy,
                'precision': precision,
                'recall': recall,
                'auc': auc,
                'final_train_acc': final_train_acc,
                'final_val_acc': final_val_acc,
                'overfitting': final_train_acc - final_val_acc
            }
            
            return metrics
            
        except Exception as e:
            print(f"Error during training: {str(e)}")
            return None
    
    def run_hyperparameter_experiments(self):
        """Run comprehensive hyperparameter experiments"""
        print("Starting hyperparameter experiments...")
        print("=" * 50)
        
        # Define hyperparameter ranges
        hyperparams = {
            'batch_size': [16, 32, 64],
            'learning_rate': [0.0001, 0.001, 0.01],
            'epochs': [20, 40, 60],
            'dropout_rate': [0.2, 0.4, 0.6],
            'patience': [3, 5, 7],
            'l2_reg': [0, 0.0001, 0.001]
        }
        
        # Create baseline configuration
        baseline_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'epochs': 20,
            'dropout_rate': 0.5,
            'patience': 5,
            'l2_reg': 0
        }
        
        self.results = []
        experiment_count = 0
        
        # Test each hyperparameter individually
        for param_name, param_values in hyperparams.items():
            print(f"\nTesting {param_name}...")
            for value in param_values:
                config = baseline_config.copy()
                config[param_name] = value
                
                experiment_count += 1
                print(f"Experiment {experiment_count}: {param_name} = {value}")
                
                metrics = self.train_and_evaluate(**config)
                if metrics:
                    metrics['experiment_type'] = param_name
                    metrics['experiment_value'] = value
                    self.results.append(metrics)
        
        # Test baseline configuration
        print(f"\nExperiment {experiment_count + 1}: Baseline configuration")
        baseline_metrics = self.train_and_evaluate(**baseline_config)
        if baseline_metrics:
            baseline_metrics['experiment_type'] = 'baseline'
            baseline_metrics['experiment_value'] = 'baseline'
            self.results.append(baseline_metrics)
        
        print(f"\n✓ Completed {len(self.results)} successful experiments")
        return self.results
    
    def analyze_results(self):
        """Analyze and visualize hyperparameter experiment results"""
        if not self.results:
            print("No results to analyze!")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(self.results)
        
        print("\nHyperparameter Experiment Results Analysis")
        print("=" * 50)
        
        # Summary statistics
        print("\nOverall Statistics:")
        print(f"Best Test Accuracy: {df['test_accuracy'].max():.4f}")
        print(f"Best AUC Score: {df['auc'].max():.4f}")
        print(f"Average Test Accuracy: {df['test_accuracy'].mean():.4f}")
        print(f"Standard Deviation: {df['test_accuracy'].std():.4f}")
        
        # Best configurations
        best_acc_idx = df['test_accuracy'].idxmax()
        best_auc_idx = df['auc'].idxmax()
        
        print(f"\nBest Accuracy Configuration:")
        best_acc_config = df.loc[best_acc_idx]
        for param in ['batch_size', 'learning_rate', 'dropout_rate', 'patience', 'l2_reg']:
            print(f"  {param}: {best_acc_config[param]}")
        print(f"  Test Accuracy: {best_acc_config['test_accuracy']:.4f}")
        
        print(f"\nBest AUC Configuration:")
        best_auc_config = df.loc[best_auc_idx]
        for param in ['batch_size', 'learning_rate', 'dropout_rate', 'patience', 'l2_reg']:
            print(f"  {param}: {best_auc_config[param]}")
        print(f"  AUC Score: {best_auc_config['auc']:.4f}")
        
        return df
    
    def plot_hyperparameter_effects(self, df):
        """Plot effects of different hyperparameters"""
        print("\nPlotting hyperparameter effects...")
        
        # Get individual parameter experiments (exclude baseline)
        param_experiments = df[df['experiment_type'] != 'baseline']
        
        # Create subplots for each hyperparameter
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        params = ['batch_size', 'learning_rate', 'dropout_rate', 'patience', 'l2_reg', 'epochs']
        
        for i, param in enumerate(params):
            param_data = param_experiments[param_experiments['experiment_type'] == param]
            
            if not param_data.empty:
                # Sort by parameter value for better visualization
                param_data = param_data.sort_values('experiment_value')
                
                # Plot test accuracy
                axes[i].plot(param_data['experiment_value'], param_data['test_accuracy'], 
                           'bo-', label='Test Accuracy', markersize=8)
                axes[i].set_title(f'Effect of {param.replace("_", " ").title()}')
                axes[i].set_xlabel(param.replace("_", " ").title())
                axes[i].set_ylabel('Test Accuracy')
                axes[i].grid(True, alpha=0.3)
                
                # Add value labels
                for j, (x, y) in enumerate(zip(param_data['experiment_value'], param_data['test_accuracy'])):
                    axes[i].annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                                   xytext=(0,10), ha='center', fontsize=8)
                
                # Special handling for learning rate (log scale)
                if param == 'learning_rate':
                    axes[i].set_xscale('log')
                    
            else:
                axes[i].text(0.5, 0.5, f'No data for {param}', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[i].transAxes)
                axes[i].set_title(f'Effect of {param.replace("_", " ").title()}')
        
        plt.tight_layout()
        plt.savefig('step6_hyperparameter_effects.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comparison_table(self, df):
        """Create detailed comparison table"""
        print("\nCreating comparison table...")
        
        # Select relevant columns
        comparison_cols = ['experiment_type', 'experiment_value', 'test_accuracy', 
                          'precision', 'recall', 'auc', 'epochs_trained', 'overfitting']
        
        comparison_df = df[comparison_cols].copy()
        comparison_df = comparison_df.sort_values('test_accuracy', ascending=False)
        
        print("\nTop 10 Configurations by Test Accuracy:")
        print(comparison_df.head(10).to_string(index=False, float_format='%.4f'))
        
        return comparison_df
    
    def plot_metrics_correlation(self, df):
        """Plot correlation between different metrics"""
        print("\nPlotting metrics correlation...")
        
        metrics_cols = ['test_accuracy', 'precision', 'recall', 'auc', 'overfitting']
        correlation_matrix = df[metrics_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.3f')
        plt.title('Correlation Between Performance Metrics')
        plt.tight_layout()
        plt.savefig('step6_metrics_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, df, filename='step6_hyperparameter_results.csv'):
        """Save results to CSV file"""
        df.to_csv(filename, index=False)
        print(f"✓ Results saved to {filename}")

def main():
    print("Step 6 - Hyperparameter Variation")
    print("=" * 50)
    
    # Initialize tuner
    tuner = HyperparameterTuner()
    
    # Run experiments
    results = tuner.run_hyperparameter_experiments()
    
    if not results:
        print("No successful experiments completed!")
        return
    
    # Analyze results
    df = tuner.analyze_results()
    
    # Create visualizations
    tuner.plot_hyperparameter_effects(df)
    tuner.plot_metrics_correlation(df)
    
    # Create comparison table
    comparison_df = tuner.create_comparison_table(df)
    
    # Save results
    tuner.save_results(df)
    
    # Save detailed results to text file
    print("\nSaving detailed results to step6_results.txt...")
    with open('step6_results.txt', 'w') as f:
        f.write("Step 6 - Hyperparameter Variation Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Experiment Summary:\n")
        f.write(f"Total Experiments: {len(df)}\n")
        f.write(f"Best Test Accuracy: {df['test_accuracy'].max():.4f}\n")
        f.write(f"Best AUC Score: {df['auc'].max():.4f}\n")
        f.write(f"Average Test Accuracy: {df['test_accuracy'].mean():.4f}\n")
        f.write(f"Standard Deviation: {df['test_accuracy'].std():.4f}\n\n")
        
        # Best configurations
        best_acc_idx = df['test_accuracy'].idxmax()
        best_acc_config = df.loc[best_acc_idx]
        
        f.write("Best Configuration (by Test Accuracy):\n")
        f.write(f"  Batch Size: {best_acc_config['batch_size']}\n")
        f.write(f"  Learning Rate: {best_acc_config['learning_rate']}\n")
        f.write(f"  Dropout Rate: {best_acc_config['dropout_rate']}\n")
        f.write(f"  Patience: {best_acc_config['patience']}\n")
        f.write(f"  L2 Regularization: {best_acc_config['l2_reg']}\n")
        f.write(f"  Test Accuracy: {best_acc_config['test_accuracy']:.4f}\n")
        f.write(f"  Precision: {best_acc_config['precision']:.4f}\n")
        f.write(f"  Recall: {best_acc_config['recall']:.4f}\n")
        f.write(f"  AUC: {best_acc_config['auc']:.4f}\n\n")
        
        f.write("Top 10 Configurations:\n")
        f.write(comparison_df.head(10).to_string(index=False, float_format='%.4f'))
    
    print("✓ Step 6 completed successfully!")
    print("Results saved to: step6_results.txt, step6_hyperparameter_results.csv")
    print("Plots saved to: step6_hyperparameter_effects.png, step6_metrics_correlation.png")
    
    return tuner, df

if __name__ == "__main__":
    tuner, df = main()