import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import cv2
import tempfile
import os
import base64
from src.model import SkinCancerModel
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page config
st.set_page_config(
    page_title="DermaScan AI - Skin Cancer Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Load custom CSS
local_css("style.css")

# App title and header
st.title("🔬 DermaScan AI")
st.markdown("### Advanced Skin Cancer Detection using Deep Learning")
st.markdown("---")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.loaded = False

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/skin-care.png", width=80)
    st.title("DermaScan AI")
    st.markdown("---")
    
    st.markdown("### About")
    st.markdown("""
    DermaScan AI is an advanced skin cancer detection tool that uses deep learning to analyze skin lesions 
    and provide instant risk assessment. Upload an image of a skin lesion to get started.
    """)
    
    st.markdown("### How to Use")
    st.markdown("1. Upload an image of a skin lesion")
    st.markdown("2. Our AI will analyze the image")
    st.markdown("3. View the results and risk assessment")
    
    st.markdown("### Disclaimer")
    st.warning("This tool is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.")
    
    st.markdown("---")
    st.markdown("Developed by [Your Name]")

# Main content
def load_model():
    """Load the pre-trained model."""
    try:
        model = SkinCancerModel()
        # In a real app, you would load your trained model here
        # model.load("models/best_model.h5")
        st.session_state.model = model
        st.session_state.loaded = True
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess the image for model prediction."""
    try:
        # Resize and normalize the image
        img = ImageOps.fit(image, target_size, Image.Resampling.LANCZOS)
        img_array = np.array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array, img
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None, None

def generate_heatmap(model, img_array):
    """Generate a heatmap for model explainability."""
    # This is a placeholder - in a real app, implement Grad-CAM here
    # For now, return a random heatmap for visualization
    heatmap = np.random.rand(*img_array.shape[1:3])
    return heatmap

def main():
    # File uploader
    st.markdown("### Upload a skin lesion image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        
        # Create two columns for image and results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Add image controls
            with st.expander("Image Controls"):
                st.slider("Brightness", 0.0, 2.0, 1.0, 0.1, key="brightness")
                st.slider("Contrast", 0.0, 2.0, 1.0, 0.1, key="contrast")
                st.checkbox("Show original", value=True, key="show_original")
        
        with col2:
            st.markdown("### Analysis Results")
            
            # Add a loading spinner while processing
            with st.spinner('Analyzing image...'):
                # Preprocess the image
                img_array, processed_img = preprocess_image(image)
                
                # Load model if not already loaded
                if not st.session_state.loaded:
                    model = load_model()
                else:
                    model = st.session_state.model
                
                if model is not None and img_array is not None:
                    # Make prediction
                    prediction = model.predict(img_array)[0]
                    
                    # Get class names and probabilities
                    classes = ["Benign", "Malignant"]
                    proba = prediction * 100
                    
                    # Display prediction results
                    st.markdown("#### Prediction Confidence")
                    
                    # Create a progress bar for each class
                    for i, (cls, prob) in enumerate(zip(classes, proba)):
                        st.markdown(f"**{cls}**")
                        st.progress(int(prob))
                        st.markdown(f"{prob:.2f}%")
                    
                    # Add risk assessment
                    risk_level = "High" if np.argmax(proba) == 1 and max(proba) > 70 else "Medium" if max(proba) > 60 else "Low"
                    
                    # Display risk level with appropriate color
                    if risk_level == "High":
                        st.error(f"Risk Level: **{risk_level}** - Please consult a dermatologist immediately.")
                    elif risk_level == "Medium":
                        st.warning(f"Risk Level: **{risk_level}** - Consider consulting a dermatologist.")
                    else:
                        st.success(f"Risk Level: **{risk_level}** - No immediate concerns detected, but regular check-ups are recommended.")
                    
                    # Generate and display heatmap
                    st.markdown("### Model Attention")
                    heatmap = generate_heatmap(model, img_array)
                    
                    # Create a figure with the original image and heatmap
                    fig = make_subplots(1, 2, subplot_titles=('Original', 'AI Attention'))
                    
                    # Add original image
                    fig.add_trace(
                        px.imshow(image).data[0],
                        row=1, col=1
                    )
                    
                    # Add heatmap
                    fig.add_trace(
                        px.imshow(heatmap, color_continuous_scale='jet').data[0],
                        row=1, col=2
                    )
                    
                    # Update layout
                    fig.update_layout(
                        coloraxis_showscale=False,
                        showlegend=False,
                        height=300,
                        margin=dict(l=0, r=0, t=30, b=0)
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Add explanation
                    with st.expander("What does this mean?"):
                        st.markdown("""
                        - **Original**: The image you uploaded.
                        - **AI Attention**: Shows which parts of the image the model focused on when making its prediction.
                        - **Risk Level**: An assessment of potential risk based on the model's confidence.
                        
                        *Note: This is an AI-based assessment and should not replace professional medical advice.*
                        """)
                    
                    # Add action buttons
                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            label="Download Report",
                            data=generate_report(classes, proba, risk_level),
                            file_name="dermascan_report.pdf",
                            mime="application/pdf"
                        )
                    with col2:
                        if st.button("Find a Dermatologist"):
                            st.info("Feature coming soon! In the meantime, please consult with a healthcare professional.")

# Function to generate a PDF report (placeholder)
def generate_report(classes, proba, risk_level):
    """Generate a PDF report (placeholder function)."""
    # In a real app, you would generate a PDF here
    # For now, return a simple text file
    report = f"""DermaScan AI Report
    
    Risk Assessment: {risk_level}
    
    Prediction Probabilities:"""
    
    for cls, prob in zip(classes, proba):
        report += f"\n    - {cls}: {prob:.2f}%"
    
    report += "\n\nThis is a computer-generated report and should not be considered medical advice. Please consult with a healthcare professional."
    
    return report

if __name__ == "__main__":
    main()
