import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

class SkinCancerDataLoader:
    def __init__(self, data_dir='data', img_size=(224, 224), batch_size=32, test_size=0.2, val_size=0.1, random_state=42):
        """
        Initialize the data loader.
        
        Args:
            data_dir (str): Directory containing the dataset
            img_size (tuple): Target image size (height, width)
            batch_size (int): Batch size for training
            test_size (float): Proportion of data to use for testing
            val_size (float): Proportion of training data to use for validation
            random_state (int): Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.classes = ['benign', 'malignant']
        self.class_indices = {cls: idx for idx, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)
        
        # Create data augmentation generator
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=val_size
        )
        
        # Validation data should not be augmented
        self.val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=val_size
        )
        
        # Test data should not be augmented
        self.test_datagen = ImageDataGenerator(rescale=1./255)
    
    def load_data(self):
        """
        Load and split the data into training, validation, and test sets.
        
        Returns:
            tuple: (train_generator, val_generator, test_generator, class_weights)
        """
        # For demonstration, we'll use a placeholder for the data loading
        # In practice, you would load your dataset here
        
        # Create dummy data for demonstration
        # In a real project, replace this with actual data loading code
        num_samples = 1000
        dummy_images = np.random.rand(num_samples, *self.img_size, 3)
        dummy_labels = np.random.randint(0, 2, size=num_samples)
        
        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split(
            dummy_images, dummy_labels, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=dummy_labels
        )
        
        # Further split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=y_train
        )
        
        # Calculate class weights for imbalanced datasets
        class_weights = self._calculate_class_weights(y_train)
        
        # Create data generators
        train_generator = self._create_generator(X_train, y_train, is_training=True)
        val_generator = self._create_generator(X_val, y_val, is_training=False)
        test_generator = self._create_generator(X_test, y_test, is_training=False)
        
        return train_generator, val_generator, test_generator, class_weights
    
    def _calculate_class_weights(self, y):
        """Calculate class weights for imbalanced datasets."""
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y),
            y=y
        )
        return dict(zip(np.unique(y), class_weights))
    
    def _create_generator(self, X, y, is_training):
        """Create a data generator for the given data."""
        datagen = self.train_datagen if is_training else self.val_datagen
        
        # In a real implementation, you would use flow_from_directory or flow
        # This is a simplified version for demonstration
        def dummy_generator():
            while True:
                for i in range(0, len(X), self.batch_size):
                    batch_X = X[i:i + self.batch_size]
                    batch_y = y[i:i + self.batch_size]
                    yield batch_X, tf.keras.utils.to_categorical(batch_y, num_classes=self.num_classes)
        
        return dummy_generator()
    
    def plot_sample_images(self, generator, num_images=4):
        """Plot sample images from the generator."""
        # Get a batch of images
        images, labels = next(generator)
        
        # Plot the images
        plt.figure(figsize=(15, 15))
        for i in range(min(num_images, len(images))):
            plt.subplot(1, num_images, i + 1)
            plt.imshow(images[i])
            plt.title(self.classes[np.argmax(labels[i])])
            plt.axis('off')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Example usage
    data_loader = SkinCancerDataLoader()
    train_gen, val_gen, test_gen, class_weights = data_loader.load_data()
    print(f"Class weights: {class_weights}")
