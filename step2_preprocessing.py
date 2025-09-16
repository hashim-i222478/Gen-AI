"""
Step 2 - Dataset Preprocessing
Sign Language Digits Dataset Preprocessing

This script preprocesses the dataset by:
1. Normalizing image pixel values to range [0,1]
2. Encoding labels as integers and one-hot vectors
3. Splitting into train, validation, and test sets (70/15/15, stratified)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import pickle

class DatasetPreprocessor:
    def __init__(self, dataset_path, target_size=(64, 64)):
        self.dataset_path = dataset_path
        self.target_size = target_size
        self.digit_folders = [str(i) for i in range(10)]
        self.images = []
        self.labels = []
        self.label_encoder = LabelEncoder()
        
    def load_and_preprocess_images(self):
        """Load all images and their labels, resize and normalize"""
        print("Loading and preprocessing images...")
        print("=" * 50)
        
        for digit in self.digit_folders:
            digit_path = os.path.join(self.dataset_path, digit)
            print(f"Processing digit {digit}...")
            
            if os.path.exists(digit_path):
                image_files = [f for f in os.listdir(digit_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                for image_file in image_files:
                    img_path = os.path.join(digit_path, image_file)
                    
                    # Load image
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Convert BGR to RGB
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        
                        # Resize to target size
                        img_resized = cv2.resize(img_rgb, self.target_size)
                        
                        # Normalize to [0,1]
                        img_normalized = img_resized.astype(np.float32) / 255.0
                        
                        self.images.append(img_normalized)
                        self.labels.append(digit)
        
        # Convert to numpy arrays
        self.images = np.array(self.images)
        self.labels = np.array(self.labels)
        
        print(f"Loaded {len(self.images)} images")
        print(f"Image shape after preprocessing: {self.images[0].shape}")
        print(f"Image pixel value range: [{self.images.min():.3f}, {self.images.max():.3f}]")
        
        return self.images, self.labels
    
    def encode_labels(self):
        """Encode labels as integers and one-hot vectors"""
        print("\nEncoding labels...")
        print("=" * 30)
        
        # Integer encoding
        self.labels_int = self.label_encoder.fit_transform(self.labels)
        
        # One-hot encoding
        self.labels_onehot = to_categorical(self.labels_int, num_classes=10)
        
        print(f"Label classes: {self.label_encoder.classes_}")
        print(f"Integer labels shape: {self.labels_int.shape}")
        print(f"One-hot labels shape: {self.labels_onehot.shape}")
        
        # Show example
        print(f"\nExample encoding:")
        for i in range(5):
            print(f"Original: {self.labels[i]} -> Integer: {self.labels_int[i]} -> One-hot: {self.labels_onehot[i]}")
        
        return self.labels_int, self.labels_onehot
    
    def split_dataset(self, test_size=0.15, val_size=0.15, random_state=42):
        """Split dataset into train, validation, and test sets (stratified)"""
        print(f"\nSplitting dataset...")
        print("=" * 30)
        
        # First split: separate test set (15%)
        X_temp, X_test, y_temp_int, y_test_int, y_temp_onehot, y_test_onehot = train_test_split(
            self.images, self.labels_int, self.labels_onehot,
            test_size=test_size, 
            stratify=self.labels_int,
            random_state=random_state
        )
        
        # Second split: separate train and validation sets from remaining data
        # val_size_adjusted accounts for the fact we're splitting the remaining 85% of data
        val_size_adjusted = val_size / (1 - test_size)
        
        X_train, X_val, y_train_int, y_val_int, y_train_onehot, y_val_onehot = train_test_split(
            X_temp, y_temp_int, y_temp_onehot,
            test_size=val_size_adjusted,
            stratify=y_temp_int,
            random_state=random_state
        )
        
        # Store splits
        self.X_train, self.X_val, self.X_test = X_train, X_val, X_test
        self.y_train_int, self.y_val_int, self.y_test_int = y_train_int, y_val_int, y_test_int
        self.y_train_onehot, self.y_val_onehot, self.y_test_onehot = y_train_onehot, y_val_onehot, y_test_onehot
        
        # Print split information
        total_samples = len(self.images)
        train_samples = len(X_train)
        val_samples = len(X_val)
        test_samples = len(X_test)
        
        print(f"Total samples: {total_samples}")
        print(f"Training samples: {train_samples} ({train_samples/total_samples*100:.1f}%)")
        print(f"Validation samples: {val_samples} ({val_samples/total_samples*100:.1f}%)")
        print(f"Test samples: {test_samples} ({test_samples/total_samples*100:.1f}%)")
        
        print(f"\nTraining set shapes:")
        print(f"  X_train: {X_train.shape}")
        print(f"  y_train_int: {y_train_int.shape}")
        print(f"  y_train_onehot: {y_train_onehot.shape}")
        
        print(f"\nValidation set shapes:")
        print(f"  X_val: {X_val.shape}")
        print(f"  y_val_int: {y_val_int.shape}")
        print(f"  y_val_onehot: {y_val_onehot.shape}")
        
        print(f"\nTest set shapes:")
        print(f"  X_test: {X_test.shape}")
        print(f"  y_test_int: {y_test_int.shape}")
        print(f"  y_test_onehot: {y_test_onehot.shape}")
        
        return (X_train, X_val, X_test, 
                y_train_int, y_val_int, y_test_int,
                y_train_onehot, y_val_onehot, y_test_onehot)
    
    def verify_class_distribution(self):
        """Verify that class distribution is maintained across splits"""
        print("\nClass Distribution Verification:")
        print("=" * 40)
        
        def get_distribution(labels):
            unique, counts = np.unique(labels, return_counts=True)
            return dict(zip(unique, counts))
        
        train_dist = get_distribution(self.y_train_int)
        val_dist = get_distribution(self.y_val_int)
        test_dist = get_distribution(self.y_test_int)
        
        # Create distribution DataFrame
        df_dist = pd.DataFrame({
            'Train': [train_dist.get(i, 0) for i in range(10)],
            'Validation': [val_dist.get(i, 0) for i in range(10)],
            'Test': [test_dist.get(i, 0) for i in range(10)]
        }, index=[f'Digit {i}' for i in range(10)])
        
        df_dist['Total'] = df_dist.sum(axis=1)
        
        print(df_dist)
        
        # Create distribution plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Absolute counts
        df_dist[['Train', 'Validation', 'Test']].plot(kind='bar', ax=ax1)
        ax1.set_title('Class Distribution - Absolute Counts')
        ax1.set_xlabel('Digit Class')
        ax1.set_ylabel('Number of Samples')
        ax1.legend()
        ax1.tick_params(axis='x', rotation=45)
        
        # Percentages
        df_perc = df_dist[['Train', 'Validation', 'Test']].div(df_dist['Total'], axis=0) * 100
        df_perc.plot(kind='bar', ax=ax2)
        ax2.set_title('Class Distribution - Percentages')
        ax2.set_xlabel('Digit Class')
        ax2.set_ylabel('Percentage (%)')
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('step2_class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df_dist
    
    def display_preprocessed_examples(self):
        """Display examples of preprocessed images and their labels"""
        print("\nDisplaying preprocessed examples...")
        
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        fig.suptitle('Preprocessed Image Examples with Labels', fontsize=16)
        
        for i in range(10):
            row = i // 5
            col = i % 5
            
            # Find first occurrence of digit i in training set
            digit_indices = np.where(self.y_train_int == i)[0]
            if len(digit_indices) > 0:
                idx = digit_indices[0]
                img = self.X_train[idx]
                label_int = self.y_train_int[idx]
                label_onehot = self.y_train_onehot[idx]
                
                axes[row, col].imshow(img)
                axes[row, col].set_title(f'Digit {label_int}\nOne-hot: {np.argmax(label_onehot)}')
                axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig('step2_preprocessed_examples.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_preprocessed_data(self, filename='preprocessed_data.pkl'):
        """Save preprocessed data to pickle file"""
        print(f"\nSaving preprocessed data to {filename}...")
        
        data = {
            'X_train': self.X_train,
            'X_val': self.X_val,
            'X_test': self.X_test,
            'y_train_int': self.y_train_int,
            'y_val_int': self.y_val_int,
            'y_test_int': self.y_test_int,
            'y_train_onehot': self.y_train_onehot,
            'y_val_onehot': self.y_val_onehot,
            'y_test_onehot': self.y_test_onehot,
            'label_encoder': self.label_encoder,
            'target_size': self.target_size
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"✓ Data saved successfully!")
        return filename

def main():
    # Dataset path
    dataset_path = r"C:\University\GEN AI AA1\Sign-Language-Digits-Dataset-master\Dataset"
    
    # Initialize preprocessor (resize images to 64x64)
    preprocessor = DatasetPreprocessor(dataset_path, target_size=(64, 64))
    
    # Load and preprocess images
    images, labels = preprocessor.load_and_preprocess_images()
    
    # Encode labels
    labels_int, labels_onehot = preprocessor.encode_labels()
    
    # Split dataset
    splits = preprocessor.split_dataset()
    
    # Verify class distribution
    distribution_df = preprocessor.verify_class_distribution()
    
    # Display preprocessed examples
    preprocessor.display_preprocessed_examples()
    
    # Save preprocessed data
    preprocessor.save_preprocessed_data()
    
    # Save results to file
    print("\nSaving results to step2_results.txt...")
    with open('step2_results.txt', 'w') as f:
        f.write("Step 2 - Dataset Preprocessing Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Original image shape: (100, 100, 3)\n")
        f.write(f"Target image shape: {preprocessor.target_size + (3,)}\n")
        f.write(f"Pixel value range: [0.0, 1.0]\n\n")
        
        f.write(f"Total samples: {len(images)}\n")
        f.write(f"Training samples: {len(preprocessor.X_train)} ({len(preprocessor.X_train)/len(images)*100:.1f}%)\n")
        f.write(f"Validation samples: {len(preprocessor.X_val)} ({len(preprocessor.X_val)/len(images)*100:.1f}%)\n")
        f.write(f"Test samples: {len(preprocessor.X_test)} ({len(preprocessor.X_test)/len(images)*100:.1f}%)\n\n")
        
        f.write("Dataset Shapes:\n")
        f.write(f"X_train: {preprocessor.X_train.shape}\n")
        f.write(f"X_val: {preprocessor.X_val.shape}\n")
        f.write(f"X_test: {preprocessor.X_test.shape}\n")
        f.write(f"y_train_int: {preprocessor.y_train_int.shape}\n")
        f.write(f"y_train_onehot: {preprocessor.y_train_onehot.shape}\n\n")
        
        f.write("Class Distribution:\n")
        f.write(distribution_df.to_string())
    
    print("✓ Step 2 completed successfully!")
    print("Results saved to: step2_results.txt")
    print("Plots saved to: step2_class_distribution.png, step2_preprocessed_examples.png")
    print("Preprocessed data saved to: preprocessed_data.pkl")
    
    return preprocessor

if __name__ == "__main__":
    preprocessor = main()