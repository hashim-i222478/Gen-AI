"""
Step 7 - Data Size Experiment
Sign Language Digits Dataset Data Size Impact Analysis

This script trains models with different portions of the training data
(50%, 70%, 100%) using the best hyperparameters from Step 6.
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

class DataSizeExperiment:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        self.results = []
        
        # Best hyperparameters (update these based on Step 6 results)
        self.best_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.4,
            'patience': 5,
            'l2_reg': 0.0001,
            'epochs': 40
        }
        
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
    
    def create_model(self, input_shape=(64, 64, 3)):
        """Create CNN model with best hyperparameters"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(self.best_config['dropout_rate']),
            Dense(10, activation='softmax')
        ])
        
        return model
    
    def train_with_data_subset(self, data_fraction):
        """Train model with a specific fraction of training data"""
        print(f"\nTraining with {data_fraction*100}% of training data...")
        
        # Calculate subset size
        subset_size = int(len(self.X_train) * data_fraction)
        
        # Create stratified subset
        indices = np.arange(len(self.X_train))
        
        # Get labels for stratification
        y_train_int = np.argmax(self.y_train_onehot, axis=1)
        
        # Stratified sampling
        if data_fraction < 1.0:
            _, subset_indices, _, _ = train_test_split(
                indices, y_train_int,
                test_size=data_fraction,
                stratify=y_train_int,
                random_state=42
            )
        else:
            subset_indices = indices
        
        # Get subset data
        X_train_subset = self.X_train[subset_indices]
        y_train_subset = self.y_train_onehot[subset_indices]
        
        print(f"Training subset size: {len(X_train_subset)} samples")
        
        # Create and compile model
        model = self.create_model()
        model.compile(
            optimizer=Adam(learning_rate=self.best_config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Create callbacks
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=self.best_config['patience'],
            restore_best_weights=True,
            verbose=0
        )
        
        # Train model
        history = model.fit(
            X_train_subset, y_train_subset,
            batch_size=self.best_config['batch_size'],
            epochs=self.best_config['epochs'],
            validation_data=(self.X_val, self.y_val_onehot),
            callbacks=[early_stopping],
            verbose=1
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
        final_val_acc = max(history.history['val_accuracy']) if history.history['val_accuracy'] else 0
        epochs_trained = len(history.history['accuracy']) if history.history['accuracy'] else 0
        
        results = {
            'data_fraction': data_fraction,
            'training_samples': len(X_train_subset),
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'precision': precision,
            'recall': recall,
            'auc': auc,
            'best_val_accuracy': final_val_acc,
            'epochs_trained': epochs_trained,
            'history': history.history
        }
        
        print(f"Results for {data_fraction*100}% data:")
        print(f"  Test Accuracy: {test_accuracy:.4f}")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  AUC Score: {auc:.4f}")
        
        return results, model
    
    def run_data_size_experiments(self):
        """Run experiments with different data sizes"""
        print("Starting data size experiments...")
        print("=" * 50)
        
        data_fractions = [0.5, 0.7, 1.0]
        models = {}
        
        for fraction in data_fractions:
            results, model = self.train_with_data_subset(fraction)
            self.results.append(results)
            models[f'{int(fraction*100)}%'] = model
        
        return self.results, models
    
    def analyze_results(self):
        """Analyze data size experiment results"""
        print("\nData Size Experiment Analysis")
        print("=" * 40)
        
        # Convert to DataFrame
        df = pd.DataFrame([{
            'Data Percentage': f"{r['data_fraction']*100}%",
            'Training Samples': r['training_samples'],
            'Test Accuracy': r['test_accuracy'],
            'Test Loss': r['test_loss'],
            'Precision': r['precision'],
            'Recall': r['recall'],
            'AUC Score': r['auc'],
            'Best Val Accuracy': r['best_val_accuracy'],
            'Epochs Trained': r['epochs_trained']
        } for r in self.results])
        
        print("\nResults Summary:")
        print(df.to_string(index=False, float_format='%.4f'))
        
        return df
    
    def plot_data_size_effects(self):
        """Plot the effects of different training data sizes"""
        print("\nPlotting data size effects...")
        
        # Extract data for plotting
        fractions = [r['data_fraction'] for r in self.results]
        training_samples = [r['training_samples'] for r in self.results]
        test_accuracies = [r['test_accuracy'] for r in self.results]
        auc_scores = [r['auc'] for r in self.results]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy vs Data Size
        axes[0, 0].plot(fractions, test_accuracies, 'bo-', markersize=8, linewidth=2)
        axes[0, 0].set_title('Test Accuracy vs Training Data Size')
        axes[0, 0].set_xlabel('Fraction of Training Data')
        axes[0, 0].set_ylabel('Test Accuracy')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xticks(fractions)
        axes[0, 0].set_xticklabels([f'{int(f*100)}%' for f in fractions])
        
        # Add value labels
        for i, (x, y) in enumerate(zip(fractions, test_accuracies)):
            axes[0, 0].annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                               xytext=(0,10), ha='center', fontweight='bold')
        
        # AUC vs Data Size
        axes[0, 1].plot(fractions, auc_scores, 'ro-', markersize=8, linewidth=2)
        axes[0, 1].set_title('AUC Score vs Training Data Size')
        axes[0, 1].set_xlabel('Fraction of Training Data')
        axes[0, 1].set_ylabel('AUC Score')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xticks(fractions)
        axes[0, 1].set_xticklabels([f'{int(f*100)}%' for f in fractions])
        
        # Add value labels
        for i, (x, y) in enumerate(zip(fractions, auc_scores)):
            axes[0, 1].annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                               xytext=(0,10), ha='center', fontweight='bold')
        
        # Accuracy vs Number of Samples
        axes[1, 0].plot(training_samples, test_accuracies, 'go-', markersize=8, linewidth=2)
        axes[1, 0].set_title('Test Accuracy vs Number of Training Samples')
        axes[1, 0].set_xlabel('Number of Training Samples')
        axes[1, 0].set_ylabel('Test Accuracy')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for i, (x, y) in enumerate(zip(training_samples, test_accuracies)):
            axes[1, 0].annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                               xytext=(0,10), ha='center', fontweight='bold')
        
        # Learning curves comparison
        for i, result in enumerate(self.results):
            if 'history' in result and 'val_accuracy' in result['history']:
                label = f"{int(result['data_fraction']*100)}% data"
                axes[1, 1].plot(result['history']['val_accuracy'], label=label, linewidth=2)
        
        axes[1, 1].set_title('Validation Accuracy Learning Curves')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Validation Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('step7_data_size_effects.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_performance_metrics(self):
        """Plot comprehensive performance metrics"""
        print("\nPlotting comprehensive performance metrics...")
        
        metrics = ['test_accuracy', 'precision', 'recall', 'auc']
        metric_names = ['Test Accuracy', 'Precision', 'Recall', 'AUC Score']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        fractions = [r['data_fraction'] for r in self.results]
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [r[metric] for r in self.results]
            
            axes[i].plot(fractions, values, 'o-', markersize=8, linewidth=2)
            axes[i].set_title(f'{name} vs Training Data Size')
            axes[i].set_xlabel('Fraction of Training Data')
            axes[i].set_ylabel(name)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xticks(fractions)
            axes[i].set_xticklabels([f'{int(f*100)}%' for f in fractions])
            
            # Add value labels
            for x, y in zip(fractions, values):
                axes[i].annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                               xytext=(0,10), ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('step7_performance_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def calculate_efficiency_metrics(self):
        """Calculate training efficiency metrics"""
        print("\nCalculating efficiency metrics...")
        
        efficiency_data = []
        
        for result in self.results:
            data_fraction = result['data_fraction']
            training_samples = result['training_samples']
            test_accuracy = result['test_accuracy']
            epochs_trained = result['epochs_trained']
            
            # Calculate efficiency metrics
            accuracy_per_sample = test_accuracy / training_samples * 1000  # Per 1000 samples
            accuracy_per_epoch = test_accuracy / epochs_trained if epochs_trained > 0 else 0
            
            efficiency_data.append({
                'Data Percentage': f"{data_fraction*100}%",
                'Training Samples': training_samples,
                'Test Accuracy': test_accuracy,
                'Epochs Trained': epochs_trained,
                'Accuracy per 1K Samples': accuracy_per_sample,
                'Accuracy per Epoch': accuracy_per_epoch
            })
        
        efficiency_df = pd.DataFrame(efficiency_data)
        
        print("\nTraining Efficiency Analysis:")
        print(efficiency_df.to_string(index=False, float_format='%.6f'))
        
        return efficiency_df

def main():
    print("Step 7 - Data Size Experiment")
    print("=" * 50)
    
    # Initialize experiment
    experiment = DataSizeExperiment()
    
    # Run experiments
    results, models = experiment.run_data_size_experiments()
    
    # Analyze results
    results_df = experiment.analyze_results()
    
    # Create visualizations
    experiment.plot_data_size_effects()
    experiment.plot_performance_metrics()
    
    # Calculate efficiency metrics
    efficiency_df = experiment.calculate_efficiency_metrics()
    
    # Save results
    print("\nSaving results to step7_results.txt...")
    with open('step7_results.txt', 'w') as f:
        f.write("Step 7 - Data Size Experiment Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Experiment Configuration:\n")
        f.write(f"Data Fractions Tested: 50%, 70%, 100%\n")
        f.write(f"Best Hyperparameters Used:\n")
        for key, value in experiment.best_config.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        f.write("Results Summary:\n")
        f.write(results_df.to_string(index=False, float_format='%.4f'))
        f.write("\n\n")
        
        f.write("Training Efficiency Analysis:\n")
        f.write(efficiency_df.to_string(index=False, float_format='%.6f'))
        f.write("\n\n")
        
        # Key insights
        max_acc_idx = results_df['Test Accuracy'].idxmax()
        best_result = results_df.iloc[max_acc_idx]
        
        f.write("Key Insights:\n")
        f.write(f"Best Performance: {best_result['Data Percentage']} data with {best_result['Test Accuracy']:.4f} accuracy\n")
        
        # Calculate improvement from 50% to 100%
        acc_50 = results_df[results_df['Data Percentage'] == '50%']['Test Accuracy'].iloc[0]
        acc_100 = results_df[results_df['Data Percentage'] == '100%']['Test Accuracy'].iloc[0]
        improvement = acc_100 - acc_50
        
        f.write(f"Accuracy improvement from 50% to 100% data: {improvement:.4f} ({improvement*100:.2f}%)\n")
    
    # Save models
    for name, model in models.items():
        model.save(f'model_data_{name}.h5')
        print(f"Model saved: model_data_{name}.h5")
    
    print("✓ Step 7 completed successfully!")
    print("Results saved to: step7_results.txt")
    print("Plots saved to: step7_data_size_effects.png, step7_performance_metrics.png")
    
    return experiment, results_df, efficiency_df

if __name__ == "__main__":
    experiment, results_df, efficiency_df = main()