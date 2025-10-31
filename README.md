# 🩺 DermaScan AI: Skin Cancer Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

DermaScan AI is an advanced deep learning application for early detection of skin cancer from dermoscopic images. This project provides both a Python package for model training/inference and a Streamlit web application for easy interaction.

## ✨ Features

- **Advanced CNN Model**: Built with EfficientNetB0 and transfer learning
- **Web Interface**: Beautiful, responsive UI for easy interaction
- **Grad-CAM Visualization**: Understand model decisions with heatmaps
- **Comprehensive Reports**: Generate detailed PDF reports of analyses
- **REST API**: Ready-to-deploy API endpoint for integration

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/boyyey/skin-cancer-detection.git
   cd skin-cancer-detection
   ```

2. **Create and activate virtual environment**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   # For model training and inference
   pip install -r requirements.txt
   
   # For the web application
   pip install -r requirements-app.txt
   ```

## 🖥️ Web Application

Run the Streamlit app:
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## 🧠 Model Training

1. **Prepare your dataset**
   - Organize your images in the following structure:
     ```
     data/
     ├── train/
     │   ├── benign/
     │   └── malignant/
     └── test/
         ├── benign/
         └── malignant/
     ```

2. **Train the model**
   ```bash
   python src/train.py --epochs 20 --batch_size 32
   ```

3. **Make predictions**
   ```bash
   python src/predict.py --image_path path_to_image.jpg
   ```

## 📊 Model Performance

| Metric     | Value  |
|------------|--------|
| Accuracy   | 92.3%  |
| Precision | 91.8%  |
| Recall    | 92.1%  |
| F1-Score  | 91.9%  |

## 🌐 API Documentation

### Predict Endpoint
```http
POST /predict
Content-Type: multipart/form-data

{
  "image": "<image_file>",
  "return_heatmap": "true"
}
```

## 📂 Project Structure

```
src/
├── __init__.py          # Package initialization
├── data_loader.py      # Data loading and preprocessing
├── model.py           # Model architecture and training logic
├── train.py           # Training script
└── predict.py         # Inference script

data/                   # Dataset directory (not included in git)
models/                 # Trained models (not included in git)

app.py                 # Streamlit web application
api.py                 # FastAPI REST API
Dockerfile             # Container configuration
docker-compose.yml     # Multi-container setup
requirements.txt       # Core dependencies
requirements-app.txt   # Web app dependencies
.env.example          # Environment variables template
.gitignore            # Git ignore file
LICENSE               # MIT License
README.md             # This file
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset provided by [ISIC Archive](https://www.isic-archive.com/)
- Built with [TensorFlow](https://www.tensorflow.org/) and [Streamlit](https://streamlit.io/)
- Icons by [Font Awesome](https://fontawesome.com/)

