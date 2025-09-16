"""
Step 3 - Data Augmentation
Sign Language Digits Dataset Data Augmentation

This script implements data augmentation techniques and compares
models trained with and without augmentation.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import seaborn as sns

class DataAugmentation:
    def __init__(self, preprocessed_data_path='preprocessed_data.pkl'):
        self.preprocessed_data_path = preprocessed_data_path
        self.load_preprocessed_data()
        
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
    
    def create_augmentation_generators(self):
        """Create data augmentation generators"""
        print("\nCreating data augmentation generators...")
        print("=" * 50)
        
        # Data augmentation configuration
        # Note: Horizontal flip set to False as it might change sign meaning
        self.train_datagen_augmented = ImageDataGenerator(
            rotation_range=15,           # ±15° rotation
            width_shift_range=0.1,       # ≤10% width shift
            height_shift_range=0.1,      # ≤10% height shift
            zoom_range=0.1,              # ≤10% zoom
            shear_range=0.1,             # Small shear angle
            horizontal_flip=False,       # Keep False for sign language
            fill_mode='nearest'
        )
        
        # Generator without augmentation (for comparison)
        self.train_datagen_normal = ImageDataGenerator()
        
        # Validation generator (no augmentation)
        self.val_datagen = ImageDataGenerator()
        
        print("Augmentation parameters:")
        print("- Rotation: ±15°")
        print("- Width/Height shift: ≤10%")
        print("- Zoom: ≤10%")
        print("- Shear: 0.1 radians")
        print("- Horizontal flip: False (preserves sign meaning)")
        
        return self.train_datagen_augmented, self.train_datagen_normal, self.val_datagen
    
    def visualize_augmentation(self, num_examples=5):
        """Visualize augmentation effects on sample images"""
        print("\nVisualizing data augmentation effects...")
        
        # Select random samples
        sample_indices = np.random.choice(len(self.X_train), num_examples, replace=False)
        
        fig, axes = plt.subplots(num_examples, 5, figsize=(20, 4*num_examples))
        fig.suptitle('Data Augmentation Examples', fontsize=16)
        
        for i, idx in enumerate(sample_indices):
            original_img = self.X_train[idx:idx+1]  # Keep batch dimension
            
            # Original image
            axes[i, 0].imshow(original_img[0])
            axes[i, 0].set_title('Original')
            axes[i, 0].axis('off')
            
            # Generate 4 augmented versions
            aug_iter = self.train_datagen_augmented.flow(original_img, batch_size=1)
            
            for j in range(1, 5):
                aug_img = next(aug_iter)[0]
                axes[i, j].imshow(aug_img)
                axes[i, j].set_title(f'Augmented {j}')
                axes[i, j].axis('off')
        
        plt.tight_layout()
        plt.savefig('step3_augmentation_examples.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_baseline_cnn(self, input_shape=(64, 64, 3)):
        """Create a baseline CNN model"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            MaxPooling2D(2, 2),
            
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, use_augmentation=True, epochs=20, batch_size=32):
        """Train model with or without augmentation"""
        print(f"\nTraining model {'with' if use_augmentation else 'without'} augmentation...")
        
        # Create model
        model = self.create_baseline_cnn()
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        )
        
        if use_augmentation:
            # Train with augmentation
            train_generator = self.train_datagen_augmented.flow(
                self.X_train, self.y_train_onehot,
                batch_size=batch_size
            )
            
            val_generator = self.val_datagen.flow(
                self.X_val, self.y_val_onehot,
                batch_size=batch_size
            )
            
            history = model.fit(
                train_generator,
                steps_per_epoch=len(self.X_train) // batch_size,
                epochs=epochs,
                validation_data=val_generator,
                validation_steps=len(self.X_val) // batch_size,
                callbacks=[early_stopping],
                verbose=1
            )
        else:
            # Train without augmentation
            history = model.fit(
                self.X_train, self.y_train_onehot,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(self.X_val, self.y_val_onehot),
                callbacks=[early_stopping],
                verbose=1
            )
        
        return model, history
    
    def evaluate_model(self, model, model_name):
        """Evaluate model on test set"""
        print(f"\nEvaluating {model_name}...")
        
        test_loss, test_accuracy = model.evaluate(self.X_test, self.y_test_onehot, verbose=0)
        
        print(f"{model_name} Test Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def plot_training_comparison(self, history_normal, history_augmented):
        """Plot training curves comparison"""
        print("\nPlotting training curves comparison...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Curves: Augmented vs Non-Augmented', fontsize=16)
        
        # Training accuracy
        axes[0, 0].plot(history_normal.history['accuracy'], label='Normal - Train', color='blue')
        axes[0, 0].plot(history_normal.history['val_accuracy'], label='Normal - Val', color='blue', linestyle='--')
        axes[0, 0].plot(history_augmented.history['accuracy'], label='Augmented - Train', color='red')
        axes[0, 0].plot(history_augmented.history['val_accuracy'], label='Augmented - Val', color='red', linestyle='--')
        axes[0, 0].set_title('Training & Validation Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Training loss
        axes[0, 1].plot(history_normal.history['loss'], label='Normal - Train', color='blue')
        axes[0, 1].plot(history_normal.history['val_loss'], label='Normal - Val', color='blue', linestyle='--')
        axes[0, 1].plot(history_augmented.history['loss'], label='Augmented - Train', color='red')
        axes[0, 1].plot(history_augmented.history['val_loss'], label='Augmented - Val', color='red', linestyle='--')
        axes[0, 1].set_title('Training & Validation Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Final epoch comparison - Accuracy
        normal_final_acc = history_normal.history['val_accuracy'][-1]
        augmented_final_acc = history_augmented.history['val_accuracy'][-1]
        
        axes[1, 0].bar(['Normal', 'Augmented'], [normal_final_acc, augmented_final_acc], 
                      color=['blue', 'red'], alpha=0.7)
        axes[1, 0].set_title('Final Validation Accuracy')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_ylim(0, 1)
        for i, v in enumerate([normal_final_acc, augmented_final_acc]):
            axes[1, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        # Training stability (validation loss std)
        normal_val_loss_std = np.std(history_normal.history['val_loss'])
        augmented_val_loss_std = np.std(history_augmented.history['val_loss'])
        
        axes[1, 1].bar(['Normal', 'Augmented'], [normal_val_loss_std, augmented_val_loss_std], 
                      color=['blue', 'red'], alpha=0.7)
        axes[1, 1].set_title('Validation Loss Stability (Lower is Better)')
        axes[1, 1].set_ylabel('Standard Deviation')
        for i, v in enumerate([normal_val_loss_std, augmented_val_loss_std]):
            axes[1, 1].text(i, v + v*0.05, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('step3_training_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comparison_summary(self, results_normal, results_augmented):
        """Create summary comparison table"""
        print("\nCreating comparison summary...")
        
        comparison_data = {
            'Metric': ['Test Loss', 'Test Accuracy'],
            'Normal Model': [results_normal[0], results_normal[1]],
            'Augmented Model': [results_augmented[0], results_augmented[1]],
            'Improvement': [
                results_normal[0] - results_augmented[0],  # Lower loss is better
                results_augmented[1] - results_normal[1]   # Higher accuracy is better
            ]
        }
        
        import pandas as pd
        df_comparison = pd.DataFrame(comparison_data)
        
        print("\nComparison Summary:")
        print("=" * 50)
        print(df_comparison.to_string(index=False, float_format='%.4f'))
        
        # Visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Test accuracy comparison
        accuracies = [results_normal[1], results_augmented[1]]
        ax1.bar(['Normal', 'Augmented'], accuracies, color=['blue', 'red'], alpha=0.7)
        ax1.set_title('Test Accuracy Comparison')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        for i, v in enumerate(accuracies):
            ax1.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        # Test loss comparison
        losses = [results_normal[0], results_augmented[0]]
        ax2.bar(['Normal', 'Augmented'], losses, color=['blue', 'red'], alpha=0.7)
        ax2.set_title('Test Loss Comparison')
        ax2.set_ylabel('Loss')
        for i, v in enumerate(losses):
            ax2.text(i, v + v*0.05, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('step3_test_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df_comparison

def main():
    print("Step 3 - Data Augmentation")
    print("=" * 50)
    
    # Initialize augmentation handler
    augmentation = DataAugmentation()
    
    # Create augmentation generators
    train_datagen_aug, train_datagen_normal, val_datagen = augmentation.create_augmentation_generators()
    
    # Visualize augmentation effects
    augmentation.visualize_augmentation()
    
    # Train model without augmentation
    print("\n" + "="*50)
    print("TRAINING MODEL WITHOUT AUGMENTATION")
    print("="*50)
    model_normal, history_normal = augmentation.train_model(
        use_augmentation=False, 
        epochs=20, 
        batch_size=32
    )
    
    # Evaluate normal model
    results_normal = augmentation.evaluate_model(model_normal, "Normal Model")
    
    # Train model with augmentation
    print("\n" + "="*50)
    print("TRAINING MODEL WITH AUGMENTATION")
    print("="*50)
    model_augmented, history_augmented = augmentation.train_model(
        use_augmentation=True, 
        epochs=20, 
        batch_size=32
    )
    
    # Evaluate augmented model
    results_augmented = augmentation.evaluate_model(model_augmented, "Augmented Model")
    
    # Plot training comparison
    augmentation.plot_training_comparison(history_normal, history_augmented)
    
    # Create comparison summary
    comparison_df = augmentation.create_comparison_summary(results_normal, results_augmented)
    
    # Save results
    print("\nSaving results to step3_results.txt...")
    with open('step3_results.txt', 'w') as f:
        f.write("Step 3 - Data Augmentation Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Augmentation Parameters:\n")
        f.write("- Rotation: ±15°\n")
        f.write("- Width/Height shift: ≤10%\n")
        f.write("- Zoom: ≤10%\n")
        f.write("- Shear: 0.1 radians\n")
        f.write("- Horizontal flip: False (preserves sign meaning)\n\n")
        
        f.write("Model Comparison:\n")
        f.write(comparison_df.to_string(index=False, float_format='%.4f'))
        f.write("\n\n")
        
        f.write(f"Normal Model Test Results:\n")
        f.write(f"  Test Loss: {results_normal[0]:.4f}\n")
        f.write(f"  Test Accuracy: {results_normal[1]:.4f}\n\n")
        
        f.write(f"Augmented Model Test Results:\n")
        f.write(f"  Test Loss: {results_augmented[0]:.4f}\n")
        f.write(f"  Test Accuracy: {results_augmented[1]:.4f}\n\n")
        
        accuracy_improvement = results_augmented[1] - results_normal[1]
        f.write(f"Accuracy Improvement: {accuracy_improvement:.4f} ({accuracy_improvement*100:.2f}%)\n")
    
    # Save models
    model_normal.save('model_normal.h5')
    model_augmented.save('model_augmented.h5')
    
    print("✓ Step 3 completed successfully!")
    print("Results saved to: step3_results.txt")
    print("Plots saved to: step3_augmentation_examples.png, step3_training_comparison.png, step3_test_comparison.png")
    print("Models saved to: model_normal.h5, model_augmented.h5")
    
    return augmentation, model_normal, model_augmented, results_normal, results_augmented

if __name__ == "__main__":
    augmentation, model_normal, model_augmented, results_normal, results_augmented = main()