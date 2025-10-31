import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tensorflow.keras.utils import plot_model

# Import custom modules
from data_loader import SkinCancerDataLoader
from model import SkinCancerModel

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train a skin cancer detection model.')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing the dataset')
    parser.add_argument('--img_size', type=int, nargs=2, default=[224, 224],
                        metavar=('HEIGHT', 'WIDTH'),
                        help='Image size (height, width)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs to train')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='Directory to save the trained model')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Proportion of data to use for testing')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='Proportion of training data to use for validation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    return parser.parse_args()

def setup_directories(output_dir):
    """Create necessary directories if they don't exist."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)

def plot_training_history(history, output_dir):
    """Plot training and validation metrics."""
    # Create a figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot training & validation accuracy values
    ax1.plot(history.history['accuracy'])
    ax1.plot(history.history['val_accuracy'])
    ax1.set_title('Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot training & validation loss values
    ax2.plot(history.history['loss'])
    ax2.plot(history.history['val_loss'])
    ax2.set_title('Model Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(['Train', 'Validation'], loc='upper left')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    plt.close()

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    
    # Setup directories
    setup_directories(args.output_dir)
    
    # Initialize data loader
    print("Loading data...")
    data_loader = SkinCancerDataLoader(
        data_dir=args.data_dir,
        img_size=tuple(args.img_size),
        batch_size=args.batch_size,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed
    )
    
    # Load data
    train_generator, val_generator, test_generator, class_weights = data_loader.load_data()
    
    # Initialize model
    print("Initializing model...")
    model = SkinCancerModel(
        input_shape=(*args.img_size, 3),
        num_classes=2,
        learning_rate=args.learning_rate
    )
    
    # Print model summary
    model.get_model_summary()
    
    # Train model
    print("Training model...")
    history = model.train(
        train_generator=train_generator,
        val_generator=val_generator,
        epochs=args.epochs,
        class_weights=class_weights
    )
    
    # Save the final model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(args.output_dir, f'skin_cancer_model_{timestamp}.h5')
    model.save(model_path)
    
    # Plot training history
    plot_training_history(history, args.output_dir)
    
    # Evaluate on test set
    print("Evaluating on test set...")
    test_metrics = model.evaluate(test_generator)
    print("\nTest Metrics:")
    for metric_name, metric_value in test_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    
    # Save test metrics to file
    with open(os.path.join(args.output_dir, 'test_metrics.txt'), 'w') as f:
        for metric_name, metric_value in test_metrics.items():
            f.write(f"{metric_name}: {metric_value:.4f}\n")
    
    print(f"\nTraining completed. Model saved to {model_path}")

if __name__ == "__main__":
    main()
