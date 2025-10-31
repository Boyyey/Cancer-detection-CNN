import tensorflow as tf
from tensorflow.keras import layers, models, applications, optimizers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
import numpy as np

class SkinCancerModel:
    def __init__(self, input_shape=(224, 224, 3), num_classes=2, learning_rate=0.001):
        """
        Initialize the Skin Cancer Detection Model.
        
        Args:
            input_shape (tuple): Shape of input images (height, width, channels)
            num_classes (int): Number of output classes
            learning_rate (float): Learning rate for the optimizer
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = self._build_model()
    
    def _build_model(self):
        """Build and compile the CNN model."""
        # Use EfficientNetB0 as base model with pre-trained weights
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        
        # Freeze the base model layers
        base_model.trainable = False
        
        # Create new model on top
        inputs = tf.keras.Input(shape=self.input_shape)
        
        # Preprocess input for EfficientNet
        x = applications.efficientnet.preprocess_input(inputs)
        
        # Get base model output
        x = base_model(x, training=False)
        
        # Add custom layers
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        model = Model(inputs, outputs)
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        return model
    
    def get_model_summary(self):
        """Print model summary."""
        return self.model.summary()
    
    def train(self, train_generator, val_generator, epochs=10, steps_per_epoch=None, validation_steps=None, class_weights=None):
        """
        Train the model.
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            epochs (int): Number of training epochs
            steps_per_epoch: Number of steps per epoch
            validation_steps: Number of validation steps
            class_weights: Dictionary of class weights for imbalanced data
            
        Returns:
            History object containing training/validation metrics
        """
        # Add callbacks
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath='models/best_model.h5',
                save_best_only=True,
                monitor='val_loss',
                mode='min',
                verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train the model
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            class_weight=class_weights
        )
        
        return history
    
    def evaluate(self, test_generator, steps=None):
        """
        Evaluate the model on test data.
        
        Args:
            test_generator: Test data generator
            steps: Number of test steps
            
        Returns:
            dict: Evaluation metrics
        """
        return self.model.evaluate(test_generator, steps=steps, return_dict=True)
    
    def predict(self, image):
        """
        Make predictions on a single image.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            numpy.ndarray: Predicted class probabilities
        """
        # Add batch dimension if needed
        if len(image.shape) == 3:
            image = tf.expand_dims(image, axis=0)
            
        return self.model.predict(image)
    
    def save(self, filepath):
        """Save the model to a file."""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load a model from a file."""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self


def create_gradcam_model(model):
    """
    Create a model that outputs the last convolutional layer and the predictions.
    
    Args:
        model: Trained Keras model
        
    Returns:
        Model that outputs (predictions, last_conv_layer_output)
    """
    # Get the last convolutional layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if 'conv' in layer.name:
            last_conv_layer = layer.output
            break
    
    if last_conv_layer is None:
        raise ValueError("No convolutional layer found in the model.")
    
    # Create a new model that outputs the last conv layer and the predictions
    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.output, last_conv_layer]
    )
    
    return grad_model
