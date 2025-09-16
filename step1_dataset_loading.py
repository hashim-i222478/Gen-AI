"""
Step 1 - Dataset Loading & Verification
Sign Language Digits Dataset Analysis

This script loads the dataset, counts images per digit, verifies image shapes,
and displays sample images from each class.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
import random

class DatasetLoader:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.digit_folders = [str(i) for i in range(10)]
        self.image_counts = {}
        self.sample_images = {}
        self.image_shapes = {}
        
    def load_dataset_info(self):
        """Load dataset information including counts and sample images"""
        print("Loading Sign Language Digits Dataset...")
        print("=" * 50)
        
        for digit in self.digit_folders:
            digit_path = os.path.join(self.dataset_path, digit)
            if os.path.exists(digit_path):
                # Count images in each digit folder
                image_files = [f for f in os.listdir(digit_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                self.image_counts[digit] = len(image_files)
                
                # Load sample images and get shape information
                sample_files = random.sample(image_files, min(3, len(image_files)))
                self.sample_images[digit] = []
                
                for sample_file in sample_files:
                    img_path = os.path.join(digit_path, sample_file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Convert BGR to RGB for matplotlib
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        self.sample_images[digit].append((img_rgb, sample_file))
                        
                        # Store shape information
                        if digit not in self.image_shapes:
                            self.image_shapes[digit] = img_rgb.shape
                            
        return self.image_counts, self.sample_images, self.image_shapes
    
    def display_class_distribution(self):
        """Display class distribution table"""
        print("\nClass Distribution Table:")
        print("=" * 30)
        
        # Create DataFrame for better visualization
        df = pd.DataFrame(list(self.image_counts.items()), 
                         columns=['Digit', 'Number of Images'])
        df = df.sort_values('Digit')
        
        print(df.to_string(index=False))
        
        total_images = sum(self.image_counts.values())
        print(f"\nTotal Images: {total_images}")
        print(f"Average Images per Class: {total_images/10:.1f}")
        
        return df
    
    def verify_image_shapes(self):
        """Verify image shapes and display shape information"""
        print("\nImage Shape Verification:")
        print("=" * 30)
        
        unique_shapes = set(self.image_shapes.values())
        print(f"Number of unique shapes found: {len(unique_shapes)}")
        
        for digit, shape in self.image_shapes.items():
            height, width, channels = shape
            print(f"Digit {digit}: {height}x{width}x{channels}")
            
        # Check if all images have the expected 64x64 shape
        expected_shape = (64, 64, 3)  # Assuming RGB images
        shapes_match = all(shape == expected_shape for shape in self.image_shapes.values())
        
        if shapes_match:
            print(f"\n✓ All images have the expected shape: {expected_shape}")
        else:
            print(f"\n⚠ Warning: Not all images have the expected shape {expected_shape}")
            print("Actual shapes found:")
            for shape in unique_shapes:
                print(f"  - {shape}")
                
        return unique_shapes
    
    def display_sample_images(self):
        """Display sample images from each class"""
        print("\nDisplaying Sample Images...")
        
        fig, axes = plt.subplots(10, 3, figsize=(12, 20))
        fig.suptitle('Sign Language Digits Dataset - Sample Images', fontsize=16, y=0.98)
        
        for i, digit in enumerate(self.digit_folders):
            if digit in self.sample_images:
                samples = self.sample_images[digit]
                
                for j, (img, filename) in enumerate(samples):
                    if j < 3:  # Display up to 3 samples
                        axes[i, j].imshow(img)
                        axes[i, j].set_title(f'Digit {digit}\n{filename}', fontsize=10)
                        axes[i, j].axis('off')
                
                # Fill empty subplots if less than 3 samples
                for j in range(len(samples), 3):
                    axes[i, j].axis('off')
                    axes[i, j].text(0.5, 0.5, 'No Image', 
                                   horizontalalignment='center',
                                   verticalalignment='center',
                                   transform=axes[i, j].transAxes)
        
        plt.tight_layout()
        plt.savefig('step1_sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_distribution_plot(self):
        """Create a bar plot of class distribution"""
        digits = list(self.image_counts.keys())
        counts = list(self.image_counts.values())
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(digits, counts, color='skyblue', edgecolor='navy', alpha=0.7)
        plt.title('Sign Language Digits Dataset - Class Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Digit Class', fontsize=12)
        plt.ylabel('Number of Images', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('step1_class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return digits, counts

def main():
    # Dataset path
    dataset_path = r"C:\University\GEN AI AA1\Sign-Language-Digits-Dataset-master\Dataset"
    
    # Initialize dataset loader
    loader = DatasetLoader(dataset_path)
    
    # Load dataset information
    image_counts, sample_images, image_shapes = loader.load_dataset_info()
    
    # Display class distribution
    distribution_df = loader.display_class_distribution()
    
    # Verify image shapes
    unique_shapes = loader.verify_image_shapes()
    
    # Create distribution plot
    digits, counts = loader.create_distribution_plot()
    
    # Display sample images
    loader.display_sample_images()
    
    # Save results to file
    print("\nSaving results to step1_results.txt...")
    with open('step1_results.txt', 'w') as f:
        f.write("Step 1 - Dataset Loading & Verification Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Class Distribution:\n")
        f.write(distribution_df.to_string(index=False) + "\n\n")
        
        f.write(f"Total Images: {sum(counts)}\n")
        f.write(f"Average Images per Class: {sum(counts)/10:.1f}\n\n")
        
        f.write("Image Shapes Found:\n")
        for shape in unique_shapes:
            f.write(f"  - {shape}\n")
        
        f.write(f"\nExpected Shape Verification: ")
        expected_shape = (64, 64, 3)
        shapes_match = all(shape == expected_shape for shape in image_shapes.values())
        f.write("PASSED" if shapes_match else "FAILED")
        f.write(f" (Expected: {expected_shape})\n")
    
    print("✓ Step 1 completed successfully!")
    print("Results saved to: step1_results.txt")
    print("Plots saved to: step1_class_distribution.png, step1_sample_images.png")
    
    return loader

if __name__ == "__main__":
    loader = main()