"""
Step 4 - Baseline CNN Model
Sign Language Digits Dataset Baseline CNN

This script builds and trains a baseline CNN model for sign language digit classification.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import seaborn as sns

class BaselineCNN:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        self.model = None
        self.history = None
        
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
        
        print(f"✓ Data loaded successfully!")
        print(f"Training set: {self.X_train.shape}")
        print(f"Validation set: {self.X_val.shape}")
        print(f"Test set: {self.X_test.shape}")
    
    def create_baseline_model(self, input_shape=(64, 64, 3)):
        """Create baseline CNN model"""
        print("\nCreating baseline CNN model...")
        print("=" * 40)
        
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
            
            # Fourth Convolutional Block (Optional)
            Conv2D(256, (3, 3), activation='relu', name='conv4'),
            BatchNormalization(name='bn4'),
            MaxPooling2D(2, 2, name='pool4'),
            
            # Flatten and Dense layers
            Flatten(name='flatten'),
            Dense(512, activation='relu', name='dense1'),
            Dropout(0.5, name='dropout1'),
            Dense(128, activation='relu', name='dense2'),
            Dropout(0.3, name='dropout2'),
            Dense(10, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        # Print model summary
        print("Model Architecture:")
        print(model.summary())
        
        return model
    
    def create_callbacks(self):
        """Create training callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=7,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train_model(self, epochs=20, batch_size=32):
        """Train the baseline CNN model"""
        print("\nTraining baseline CNN model...")
        print("=" * 40)
        
        if self.model is None:
            self.create_baseline_model()
        
        callbacks = self.create_callbacks()
        
        # Train the model
        self.history = self.model.fit(
            self.X_train, self.y_train_onehot,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(self.X_val, self.y_val_onehot),
            callbacks=callbacks,
            verbose=1
        )
        
        print("✓ Training completed!")
        return self.history
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("\nEvaluating model...")
        print("=" * 30)
        
        # Evaluate on training set
        train_loss, train_accuracy = self.model.evaluate(self.X_train, self.y_train_onehot, verbose=0)
        
        # Evaluate on validation set
        val_loss, val_accuracy = self.model.evaluate(self.X_val, self.y_val_onehot, verbose=0)
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test_onehot, verbose=0)
        
        print(f"Training Results:")
        print(f"  Loss: {train_loss:.4f}")
        print(f"  Accuracy: {train_accuracy:.4f}")
        
        print(f"\nValidation Results:")
        print(f"  Loss: {val_loss:.4f}")
        print(f"  Accuracy: {val_accuracy:.4f}")
        
        print(f"\nTest Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_accuracy:.4f}")
        
        return {
            'train': (train_loss, train_accuracy),
            'val': (val_loss, val_accuracy),
            'test': (test_loss, test_accuracy)
        }
    
    def plot_training_curves(self):
        """Plot training and validation curves"""
        print("\nPlotting training curves...")
        
        if self.history is None:
            print("No training history available!")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy', color='blue')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy', color='red')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss', color='blue')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss', color='red')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('step4_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Plot detailed training metrics
        self.plot_detailed_metrics()
    
    def plot_detailed_metrics(self):
        """Plot detailed training metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Detailed Training Metrics', fontsize=16)
        
        epochs = range(1, len(self.history.history['accuracy']) + 1)
        
        # Accuracy comparison
        axes[0, 0].plot(epochs, self.history.history['accuracy'], 'bo-', label='Training', markersize=4)
        axes[0, 0].plot(epochs, self.history.history['val_accuracy'], 'ro-', label='Validation', markersize=4)
        axes[0, 0].set_title('Accuracy Over Time')
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss comparison
        axes[0, 1].plot(epochs, self.history.history['loss'], 'bo-', label='Training', markersize=4)
        axes[0, 1].plot(epochs, self.history.history['val_loss'], 'ro-', label='Validation', markersize=4)
        axes[0, 1].set_title('Loss Over Time')
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Training vs Validation gap (Overfitting indicator)
        acc_gap = np.array(self.history.history['accuracy']) - np.array(self.history.history['val_accuracy'])
        axes[1, 0].plot(epochs, acc_gap, 'go-', markersize=4)
        axes[1, 0].set_title('Accuracy Gap (Training - Validation)')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Accuracy Difference')
        axes[1, 0].grid(True)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Learning rate (if available)
        if 'lr' in self.history.history:
            axes[1, 1].plot(epochs, self.history.history['lr'], 'mo-', markersize=4)
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_xlabel('Epochs')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Tracked', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[1, 1].transAxes, fontsize=12)
            axes[1, 1].set_title('Learning Rate Schedule')
        
        plt.tight_layout()
        plt.savefig('step4_detailed_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
    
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
            'output_shape': self.model.output_shape
        }
        
        return summary_info
    
    def save_model(self, filename='baseline_cnn_model.h5'):
        """Save the trained model"""
        if self.model is not None:
            self.model.save(filename)
            print(f"✓ Model saved to {filename}")
        else:
            print("No model to save!")

def main():
    print("Step 4 - Baseline CNN Model")
    print("=" * 50)
    
    # Initialize baseline CNN
    baseline_cnn = BaselineCNN()
    
    # Create and compile model
    model = baseline_cnn.create_baseline_model()
    
    # Train model
    history = baseline_cnn.train_model(epochs=20, batch_size=32)
    
    # Evaluate model
    results = baseline_cnn.evaluate_model()
    
    # Plot training curves
    baseline_cnn.plot_training_curves()
    
    # Get model summary
    model_info = baseline_cnn.get_model_summary_info()
    
    # Save model
    baseline_cnn.save_model()
    
    # Save results to file
    print("\nSaving results to step4_results.txt...")
    with open('step4_results.txt', 'w') as f:
        f.write("Step 4 - Baseline CNN Model Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Model Architecture Summary:\n")
        f.write(f"  Total Parameters: {model_info['total_params']:,}\n")
        f.write(f"  Trainable Parameters: {model_info['trainable_params']:,}\n")
        f.write(f"  Non-trainable Parameters: {model_info['non_trainable_params']:,}\n")
        f.write(f"  Model Size: {model_info['model_size_mb']:.2f} MB\n")
        f.write(f"  Input Shape: {model_info['input_shape']}\n")
        f.write(f"  Output Shape: {model_info['output_shape']}\n\n")
        
        f.write("Training Configuration:\n")
        f.write("  Optimizer: Adam (lr=0.001)\n")
        f.write("  Loss Function: Categorical Crossentropy\n")
        f.write("  Batch Size: 32\n")
        f.write("  Epochs: 20 (with early stopping)\n")
        f.write("  Callbacks: EarlyStopping, ReduceLROnPlateau\n\n")
        
        f.write("Final Results:\n")
        f.write(f"  Training Loss: {results['train'][0]:.4f}\n")
        f.write(f"  Training Accuracy: {results['train'][1]:.4f}\n")
        f.write(f"  Validation Loss: {results['val'][0]:.4f}\n")
        f.write(f"  Validation Accuracy: {results['val'][1]:.4f}\n")
        f.write(f"  Test Loss: {results['test'][0]:.4f}\n")
        f.write(f"  Test Accuracy: {results['test'][1]:.4f}\n\n")
        
        f.write("Training History Summary:\n")
        f.write(f"  Best Validation Accuracy: {max(history.history['val_accuracy']):.4f}\n")
        f.write(f"  Best Validation Loss: {min(history.history['val_loss']):.4f}\n")
        f.write(f"  Total Epochs Trained: {len(history.history['accuracy'])}\n")
    
    print("✓ Step 4 completed successfully!")
    print("Results saved to: step4_results.txt")
    print("Plots saved to: step4_training_curves.png, step4_detailed_metrics.png")
    print("Model saved to: baseline_cnn_model.h5")
    
    return baseline_cnn, results

if __name__ == "__main__":
    baseline_cnn, results = main()