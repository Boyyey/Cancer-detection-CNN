import os
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.preprocessing import image

# Import custom modules
from model import SkinCancerModel, create_gradcam_model

# Set a consistent style for plots
plt.style.use('ggplot')

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Make predictions using a trained skin cancer detection model.')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to the input image')
    parser.add_argument('--model_path', type=str, default='models/best_model.h5',
                        help='Path to the trained model')
    parser.add_argument('--img_size', type=int, nargs=2, default=[224, 224],
                        metavar=('HEIGHT', 'WIDTH'),
                        help='Image size (height, width) that the model expects')
    parser.add_argument('--output_dir', type=str, default='predictions',
                        help='Directory to save the prediction results')
    return parser.parse_args()

def preprocess_image(img_path, target_size):
    """Load and preprocess an image for prediction."""
    # Load image in grayscale
    img = image.load_img(img_path, target_size=target_size, color_mode='rgb')
    
    # Convert to numpy array and normalize
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize to [0,1]
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array, img

def generate_gradcam(model, img_array, pred_index=None):
    """Generate Grad-CAM visualization for the given image and model."""
    # Create Grad-CAM model
    grad_model = create_gradcam_model(model.model)
    
    # Get the score for the target class
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]
    
    # Compute gradients
    grads = tape.gradient(loss, conv_outputs)
    
    # Pool the gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Get the output of the last convolutional layer
    conv_outputs = conv_outputs[0]
    
    # Weight the output feature map with the gradients
    for i in range(pooled_grads.shape[0]):
        conv_outputs = conv_outputs[:, :, i] * pooled_grads[i]
    
    # Generate heatmap
    heatmap = tf.reduce_mean(conv_outputs, axis=-1)
    
    # ReLU on top of the heatmap
    heatmap = np.maximum(heatmap, 0)
    
    # Normalize the heatmap
    heatmap = heatmap / np.max(heatmap)
    
    return heatmap

def apply_heatmap(original_img, heatmap, alpha=0.4):
    """Apply heatmap on the original image."""
    # Convert heatmap to RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Convert original image to RGB if grayscale
    original_img = np.array(original_img)
    if len(original_img.shape) == 2:
        original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    
    # Resize heatmap to match the original image size
    heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Superimpose the heatmap on original image
    superimposed_img = heatmap * alpha + original_img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype('uint8')
    
    return superimposed_img

def plot_prediction(original_img, heatmap, superimposed_img, prediction, class_names, output_path):
    """Plot the original image, heatmap, and the final prediction."""
    # Create figure and subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Plot heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Plot superimposed image
    axes[2].imshow(superimposed_img)
    axes[2].set_title('Prediction: {}\nConfidence: {:.2f}%'.format(
        class_names[np.argmax(prediction)], 
        np.max(prediction) * 100
    ))
    axes[2].axis('off')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Class names
    class_names = ['Benign', 'Malignant']
    
    # Load and preprocess the image
    print(f"Loading and preprocessing image: {args.image_path}")
    img_array, original_img = preprocess_image(args.image_path, tuple(args.img_size))
    
    # Load the trained model
    print(f"Loading model from: {args.model_path}")
    model = SkinCancerModel(input_shape=(*args.img_size, 3), num_classes=2)
    model.load(args.model_path)
    
    # Make prediction
    print("Making prediction...")
    prediction = model.predict(img_array)[0]
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    print(f"\nPrediction: {class_names[predicted_class]}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Class probabilities:")
    for i, prob in enumerate(prediction):
        print(f"  {class_names[i]}: {prob*100:.2f}%")
    
    # Generate Grad-CAM heatmap
    print("\nGenerating Grad-CAM visualization...")
    heatmap = generate_gradcam(model, img_array)
    
    # Apply heatmap to the original image
    superimposed_img = apply_heatmap(original_img, heatmap)
    
    # Save the visualization
    output_path = os.path.join(args.output_dir, 'prediction_visualization.png')
    plot_prediction(original_img, heatmap, superimposed_img, prediction, class_names, output_path)
    
    print(f"\nVisualization saved to: {output_path}")
    print("\nPrediction complete!")

if __name__ == "__main__":
    main()
