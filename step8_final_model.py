"""
Step 8 - Final Model
Sign Language Digits Dataset Final Model Training

This script trains the final CNN model with the best hyperparameters
on the full training+validation set and evaluates on the test set.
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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)
import seaborn as sns

class FinalModel:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        
        # Best hyperparameters from Step 6 (update based on actual results)
        self.best_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.4,
            'patience': 7,
            'l2_reg': 0.0001,
            'epochs': 50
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
        
        # Combine training and validation sets for final training
        self.X_train_final = np.concatenate([self.X_train, self.X_val], axis=0)
        self.y_train_final = np.concatenate([self.y_train_onehot, self.y_val_onehot], axis=0)
        
        print(f"✓ Data loaded successfully!")
        print(f"Original training set: {self.X_train.shape}")
        print(f"Original validation set: {self.X_val.shape}")
        print(f"Combined training set: {self.X_train_final.shape}")
        print(f"Test set: {self.X_test.shape}")
    
    def create_final_model(self, input_shape=(64, 64, 3)):
        """Create the final CNN model with best architecture"""
        print("\nCreating final model architecture...")
        
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv1'),
            BatchNormalization(name='bn1'),
            MaxPooling2D(2, 2, name='pool1'),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu', name='conv2'),
            BatchNormalization(name='bn2'),
            MaxPooling2D(2, 2, name='pool2'),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu', name='conv3'),
            BatchNormalization(name='bn3'),
            MaxPooling2D(2, 2, name='pool3'),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), activation='relu', name='conv4'),
            BatchNormalization(name='bn4'),
            MaxPooling2D(2, 2, name='pool4'),
            
            # Dense layers
            Flatten(name='flatten'),
            Dense(512, activation='relu', name='dense1'),
            Dropout(self.best_config['dropout_rate'], name='dropout1'),
            Dense(128, activation='relu', name='dense2'),
            Dropout(self.best_config['dropout_rate'] * 0.6, name='dropout2'),
            Dense(10, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=self.best_config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Final Model Architecture:")
        model.summary()
        
        return model
    
    def create_callbacks(self):
        """Create training callbacks for final model"""
        callbacks = [
            EarlyStopping(
                monitor='loss',  # Monitor training loss since we don't have validation split
                patience=self.best_config['patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train_final_model(self):
        """Train the final model on combined train+validation data"""
        print("\nTraining final model on combined train+validation data...")
        print("=" * 60)
        
        # Create model
        self.model = self.create_final_model()
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Train the model
        self.history = self.model.fit(
            self.X_train_final, self.y_train_final,
            batch_size=self.best_config['batch_size'],
            epochs=self.best_config['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        print("✓ Final model training completed!")
        return self.history
    
    def evaluate_final_model(self):
        """Comprehensive evaluation of the final model"""
        print("\nEvaluating final model...")
        print("=" * 40)
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test_onehot, verbose=0)
        
        # Get predictions
        y_pred_proba = self.model.predict(self.X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate comprehensive metrics
        accuracy = accuracy_score(self.y_test_int, y_pred)
        precision_macro = precision_score(self.y_test_int, y_pred, average='macro')
        precision_micro = precision_score(self.y_test_int, y_pred, average='micro')
        recall_macro = recall_score(self.y_test_int, y_pred, average='macro')
        recall_micro = recall_score(self.y_test_int, y_pred, average='micro')
        f1_macro = f1_score(self.y_test_int, y_pred, average='macro')
        f1_micro = f1_score(self.y_test_int, y_pred, average='micro')
        
        try:
            auc_macro = roc_auc_score(self.y_test_onehot, y_pred_proba, average='macro', multi_class='ovr')
            auc_micro = roc_auc_score(self.y_test_onehot, y_pred_proba, average='micro', multi_class='ovr')
        except:
            auc_macro = 0.0
            auc_micro = 0.0
        
        # Store results
        self.final_metrics = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'precision_micro': precision_micro,
            'recall_macro': recall_macro,
            'recall_micro': recall_micro,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'auc_macro': auc_macro,
            'auc_micro': auc_micro,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        # Print results
        print("Final Model Test Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test Accuracy: {test_accuracy:.4f}")
        print(f"  Precision (Macro): {precision_macro:.4f}")
        print(f"  Precision (Micro): {precision_micro:.4f}")
        print(f"  Recall (Macro): {recall_macro:.4f}")
        print(f"  Recall (Micro): {recall_micro:.4f}")
        print(f"  F1-Score (Macro): {f1_macro:.4f}")
        print(f"  F1-Score (Micro): {f1_micro:.4f}")
        print(f"  AUC (Macro): {auc_macro:.4f}")
        print(f"  AUC (Micro): {auc_micro:.4f}")
        
        return self.final_metrics
    
    def plot_final_confusion_matrix(self):
        """Plot final confusion matrix"""
        print("\nPlotting final confusion matrix...")
        
        y_pred = self.final_metrics['y_pred']
        
        # Calculate confusion matrix
        cm = confusion_matrix(self.y_test_int, y_pred)
        
        # Create figure
        plt.figure(figsize=(12, 10))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[f'Digit {i}' for i in range(10)],
                   yticklabels=[f'Digit {i}' for i in range(10)])
        
        plt.title('Final Model - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add accuracy annotation
        accuracy = self.final_metrics['accuracy']
        plt.figtext(0.02, 0.02, f'Overall Accuracy: {accuracy:.4f}', 
                   fontsize=14, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('step8_final_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        print("\nPlotting training history...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], 'b-', linewidth=2, label='Training Accuracy')
        ax1.set_title('Final Model Training Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], 'r-', linewidth=2, label='Training Loss')
        ax2.set_title('Final Model Training Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('step8_final_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_classification_report(self):
        """Print detailed classification report"""
        print("\nFinal Model Classification Report:")
        print("=" * 50)
        
        y_pred = self.final_metrics['y_pred']
        target_names = [f'Digit {i}' for i in range(10)]
        
        report = classification_report(self.y_test_int, y_pred, 
                                     target_names=target_names,
                                     digits=4)
        print(report)
        
        return report
    
    def get_model_summary_info(self):
        """Get detailed model information"""
        if self.model is None:
            return None
        
        # Count parameters
        total_params = self.model.count_params()
        trainable_params = sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        # Get model size (approximate)
        model_size_mb = total_params * 4 / (1024 * 1024)  # Assuming 4 bytes per parameter
        
        summary_info = {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'non_trainable_params': non_trainable_params,
            'model_size_mb': model_size_mb,
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'layers': len(self.model.layers),
            'optimizer': self.model.optimizer.get_config(),
            'loss_function': self.model.loss
        }
        
        return summary_info
    
    def save_final_model(self, filename='final_sign_language_model.h5'):
        """Save the final trained model"""
        if self.model is not None:
            self.model.save(filename)
            print(f"✓ Final model saved to {filename}")
            
            # Also save in SavedModel format for production use
            savedmodel_dir = 'final_model_savedmodel'
            self.model.save(savedmodel_dir)
            print(f"✓ Final model also saved in SavedModel format: {savedmodel_dir}")
        else:
            print("No model to save!")

def main():
    print("Step 8 - Final Model Training and Evaluation")
    print("=" * 60)
    
    # Initialize final model trainer
    final_model_trainer = FinalModel()
    
    # Train final model
    history = final_model_trainer.train_final_model()
    
    # Evaluate final model
    final_metrics = final_model_trainer.evaluate_final_model()
    
    # Create visualizations
    final_model_trainer.plot_final_confusion_matrix()
    final_model_trainer.plot_training_history()
    
    # Print classification report
    classification_report = final_model_trainer.print_classification_report()
    
    # Get model summary
    model_info = final_model_trainer.get_model_summary_info()
    
    # Save final model
    final_model_trainer.save_final_model()
    
    # Save comprehensive results
    print("\nSaving comprehensive results to step8_final_results.txt...")
    with open('step8_final_results.txt', 'w') as f:
        f.write("Step 8 - Final Model Results\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Model Configuration:\n")
        f.write(f"Training Data: Combined train + validation sets\n")
        f.write(f"Total Training Samples: {len(final_model_trainer.X_train_final)}\n")
        f.write(f"Test Samples: {len(final_model_trainer.X_test)}\n\n")
        
        f.write("Best Hyperparameters Used:\n")
        for key, value in final_model_trainer.best_config.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        f.write("Model Architecture Summary:\n")
        if model_info:
            f.write(f"  Total Parameters: {model_info['total_params']:,}\n")
            f.write(f"  Trainable Parameters: {model_info['trainable_params']:,}\n")
            f.write(f"  Non-trainable Parameters: {model_info['non_trainable_params']:,}\n")
            f.write(f"  Model Size: {model_info['model_size_mb']:.2f} MB\n")
            f.write(f"  Number of Layers: {model_info['layers']}\n")
            f.write(f"  Input Shape: {model_info['input_shape']}\n")
            f.write(f"  Output Shape: {model_info['output_shape']}\n\n")
        
        f.write("Final Test Results:\n")
        f.write(f"  Test Loss: {final_metrics['test_loss']:.4f}\n")
        f.write(f"  Test Accuracy: {final_metrics['test_accuracy']:.4f}\n")
        f.write(f"  Precision (Macro): {final_metrics['precision_macro']:.4f}\n")
        f.write(f"  Precision (Micro): {final_metrics['precision_micro']:.4f}\n")
        f.write(f"  Recall (Macro): {final_metrics['recall_macro']:.4f}\n")
        f.write(f"  Recall (Micro): {final_metrics['recall_micro']:.4f}\n")
        f.write(f"  F1-Score (Macro): {final_metrics['f1_macro']:.4f}\n")
        f.write(f"  F1-Score (Micro): {final_metrics['f1_micro']:.4f}\n")
        f.write(f"  AUC (Macro): {final_metrics['auc_macro']:.4f}\n")
        f.write(f"  AUC (Micro): {final_metrics['auc_micro']:.4f}\n\n")
        
        f.write("Training History Summary:\n")
        if history and history.history:
            final_accuracy = history.history['accuracy'][-1] if history.history['accuracy'] else 0
            final_loss = history.history['loss'][-1] if history.history['loss'] else 0
            epochs_trained = len(history.history['accuracy']) if history.history['accuracy'] else 0
            
            f.write(f"  Epochs Trained: {epochs_trained}\n")
            f.write(f"  Final Training Accuracy: {final_accuracy:.4f}\n")
            f.write(f"  Final Training Loss: {final_loss:.4f}\n\n")
        
        f.write("Classification Report:\n")
        f.write(classification_report)
    
    print("✓ Step 8 completed successfully!")
    print("Final model saved to: final_sign_language_model.h5")
    print("Results saved to: step8_final_results.txt")
    print("Plots saved to: step8_final_confusion_matrix.png, step8_final_training_history.png")
    
    return final_model_trainer, final_metrics

if __name__ == "__main__":
    final_model_trainer, final_metrics = main()