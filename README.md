# 🌿 Plant Disease Identifier & Recommender

[![Python](https://img.shields.io/badge/Python-3.11.8-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-red.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-2.2.3-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A deep learning-powered web application that identifies plant diseases from leaf images and provides actionable recommendations including disease descriptions, prevention steps, and product recommendations for treatment.

## 📑 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Architecture](#project-architecture)
- [How It Works](#how-it-works)
- [Disease Classification](#disease-classification)
- [Installation](#installation)
- [Usage](#usage)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Contributing](#contributing)
- [License](#license)

## 🌟 Overview

This intelligent plant disease detection system leverages convolutional neural networks (CNN) to analyze plant leaf images and identify various diseases across multiple plant species. The system can identify **38 different classes** of plant diseases and healthy conditions across **14 plant species** including Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.

## ✨ Key Features

- **🔍 Disease Detection**: Upload plant leaf images and get instant disease identification
- **📊 Multi-Class Classification**: Supports 38 different plant disease and healthy state classifications
- **📝 Detailed Information**: Provides comprehensive disease descriptions and symptoms
- **💡 Prevention Steps**: Offers actionable prevention and treatment recommendations
- **🛒 Product Recommendations**: Suggests specific supplements/fungicides with purchase links
- **🌐 Responsive Web Interface**: User-friendly Flask-based web application
- **📱 Mobile Support**: Responsive design for mobile and desktop devices
- **🎯 High Accuracy**: CNN-based deep learning model trained on extensive plant disease datasets

## 🛠️ Tech Stack

### Backend
- **Python 3.11.8**: Core programming language
- **Flask 2.2.3**: Web framework for API and routing
- **PyTorch 2.3.1**: Deep learning framework for model inference
- **Gunicorn 20.1.0**: WSGI HTTP server for production deployment

### Deep Learning & Data Processing
- **PyTorch**: Neural network implementation and model training
- **TorchVision 0.18.1**: Image transformations and preprocessing
- **NumPy 1.24.4**: Numerical computations
- **Pandas 1.5.3**: Data manipulation for disease/supplement information
- **Pillow 9.5.0**: Image processing and handling

### Frontend
- **HTML5/CSS3**: User interface design
- **Jinja2 3.1.2**: Template engine for dynamic content rendering
- **Bootstrap** (implied): Responsive design framework

### Deployment
- **Heroku**: Cloud platform for deployment (configured via Procfile)
- **CPU-optimized PyTorch**: Lightweight inference for cloud deployment

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│              (HTML Templates + Flask Routes)                 │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    Flask Application                         │
│                        (app.py)                              │
│  • Image Upload Handler                                      │
│  • Request Routing                                           │
│  • Response Generation                                       │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  Prediction Pipeline                         │
│  1. Image Loading & Preprocessing (PIL)                      │
│  2. Image Resize (224x224)                                   │
│  3. Tensor Conversion (TorchVision)                          │
│  4. Model Inference (CNN)                                    │
│  5. Argmax Classification                                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  Data Retrieval Layer                        │
│  • disease_info.csv → Disease details & prevention           │
│  • supplement_info.csv → Product recommendations             │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    Response to User                          │
│  • Disease name & description                                │
│  • Prevention steps                                          │
│  • Supplement recommendations                                │
│  • Purchase links                                            │
└─────────────────────────────────────────────────────────────┘
```

## 🔬 How It Works

### 1. **Image Upload**
User uploads a plant leaf image through the web interface at `/submit` endpoint.

### 2. **Image Preprocessing**
```python
# Image preprocessing pipeline
image = Image.open(image_path).convert('RGB')  # Load and convert to RGB
image = image.resize((224, 224))               # Resize to model input size
input_data = TF.to_tensor(image).unsqueeze(0) # Convert to tensor [1, 3, 224, 224]
```

### 3. **CNN Inference**
The preprocessed image is fed into the trained CNN model:
- Input: 224x224x3 RGB image tensor
- Model processes through 4 convolutional blocks
- Output: Probability distribution across 38 classes
- Prediction: Argmax of output probabilities

### 4. **Information Retrieval**
Using the predicted class index:
- **Disease Information**: Retrieved from `disease_info.csv`
  - Disease name
  - Detailed description
  - Prevention and treatment steps
  - Reference images

- **Supplement Information**: Retrieved from `supplement_info.csv`
  - Recommended product names
  - Product images
  - Purchase links

### 5. **Results Display**
The system renders `submit.html` template with:
- Disease identification results
- Comprehensive disease information
- Treatment recommendations
- Product suggestions with links

## 🌱 Disease Classification

The model can identify the following **38 classes**:

| Plant Species | Diseases Supported |
|--------------|-------------------|
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** | Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn** | Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy |
| **Orange** | Huanglongbing (Citrus Greening) |
| **Peach** | Bacterial Spot, Healthy |
| **Pepper (Bell)** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Raspberry** | Healthy |
| **Soybean** | Healthy |
| **Squash** | Powdery Mildew |
| **Strawberry** | Leaf Scorch, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

*Plus: Background without leaves detection*

## 💻 Installation

### Prerequisites
- Python 3.11.8
- pip package manager
- Git (for cloning repository)

### Setup Steps

1. **Clone the Repository**
```bash
git clone <repository-url>
cd Plant_Disease_Identifier_Recommender
```

2. **Create Virtual Environment** (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

4. **Download Pre-trained Model**
Ensure `plant_disease_model_1_latest.pt` is placed in:
```
Plant-Disease-Detection/flask_app/plant_disease_model_1_latest.pt
```

5. **Verify Data Files**
Confirm the presence of:
- `Plant-Disease-Detection/flask_app/disease_info.csv`
- `Plant-Disease-Detection/flask_app/supplement_info.csv`

## 🚀 Usage

### Running Locally

1. **Navigate to Flask App Directory**
```bash
cd Plant-Disease-Detection/flask_app
```

2. **Run the Application**
```bash
python app.py
```

3. **Access the Application**
Open your browser and navigate to:
```
http://localhost:5000
```

### Using the Application

1. **Home Page**: Navigate to the landing page
2. **AI Engine**: Click "Diagnose" or navigate to `/index`
3. **Upload Image**: Select a clear image of a plant leaf showing disease symptoms
4. **Submit**: Click submit to process the image
5. **View Results**: 
   - Disease name and identification
   - Detailed description
   - Prevention measures
   - Recommended products with purchase links

### Available Routes

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Home page |
| `/index` | GET | AI diagnosis page |
| `/submit` | POST | Upload and process image |
| `/contact` | GET | Contact information |
| `/market` | GET | View all supplements |

## 🌐 Deployment

### Heroku Deployment

The application is configured for Heroku deployment:

1. **Procfile Configuration**
```
web: gunicorn "Plant-Disease-Detection.flask_app.app:app" --bind 0.0.0.0:$PORT
```

2. **Runtime Specification**
```
python-3.11.8
```

3. **Deploy Commands**
```bash
# Login to Heroku
heroku login

# Create Heroku app
heroku create your-app-name

# Push to Heroku
git push heroku main

# Open application
heroku open
```

### Environment Variables
Set the following environment variables in production:
```bash
PORT=5000  # Heroku sets this automatically
```

## 📁 Project Structure

```
Plant_Disease_Identifier_Recommender/
│
├── Plant-Disease-Detection/
│   ├── flask_app/
│   │   ├── app.py                          # Main Flask application
│   │   ├── CNN.py                          # CNN model architecture
│   │   ├── plant_disease_model_1_latest.pt # Pre-trained model weights
│   │   ├── disease_info.csv                # Disease information database
│   │   ├── supplement_info.csv             # Product recommendations database
│   │   ├── static/
│   │   │   └── uploads/                    # Uploaded images storage
│   │   │       └── Readme.md
│   │   └── templates/
│   │       ├── base.html                   # Base template
│   │       ├── home.html                   # Landing page
│   │       ├── index.html                  # Diagnosis page
│   │       ├── submit.html                 # Results page
│   │       ├── market.html                 # Products marketplace
│   │       └── contact-us.html             # Contact page
│   │
│   ├── Model/
│   │   └── PlantAI Detection Code.ipynb    # Model training notebook
│   │
│   └── test_images/                         # Test images for validation
│       └── Readme.md
│
├── requirements.txt                         # Python dependencies
├── runtime.txt                              # Python version specification
├── Procfile                                 # Heroku deployment configuration
└── README.md                                # Project documentation
```

## 🧠 Model Architecture

### CNN Architecture Details

The model uses a **custom CNN architecture** implemented in PyTorch:

```
CNN(
  ├── Convolutional Block 1
  │   ├── Conv2D(3 → 32, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(32)
  │   ├── Conv2D(32 → 32, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(32)
  │   └── MaxPool2D(2)
  │
  ├── Convolutional Block 2
  │   ├── Conv2D(32 → 64, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(64)
  │   ├── Conv2D(64 → 64, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(64)
  │   └── MaxPool2D(2)
  │
  ├── Convolutional Block 3
  │   ├── Conv2D(64 → 128, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(128)
  │   ├── Conv2D(128 → 128, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(128)
  │   └── MaxPool2D(2)
  │
  ├── Convolutional Block 4
  │   ├── Conv2D(128 → 256, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(256)
  │   ├── Conv2D(256 → 256, kernel=3, padding=1)
  │   ├── ReLU + BatchNorm2d(256)
  │   └── MaxPool2D(2)
  │
  └── Dense Layers
      ├── Dropout(0.4)
      ├── Linear(50176 → 1024)
      ├── ReLU
      ├── Dropout(0.4)
      └── Linear(1024 → 38)
)
```

### Model Characteristics
- **Input Size**: 224 × 224 × 3 (RGB images)
- **Output**: 38 classes (disease categories)
- **Parameters**: ~13M trainable parameters
- **Activation**: ReLU activation functions
- **Regularization**: Batch Normalization + Dropout (0.4)
- **Pooling**: MaxPooling for spatial dimension reduction

### Training Details
Training code is available in:
```
Plant-Disease-Detection/Model/PlantAI Detection Code.ipynb
```

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/YourFeatureName
   ```
3. **Commit your changes**
   ```bash
   git commit -m "Add some feature"
   ```
4. **Push to the branch**
   ```bash
   git push origin feature/YourFeatureName
   ```
5. **Open a Pull Request**

### Areas for Contribution
- 🔬 Adding more plant species and diseases
- 🎨 Improving UI/UX design
- 📊 Enhancing model accuracy
- 🌍 Adding multi-language support
- 📱 Developing mobile application
- 🧪 Adding unit tests and integration tests
- 📚 Improving documentation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Plant Village Dataset for training data
- PyTorch community for deep learning framework
- Flask community for web framework
- Contributors and maintainers

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub.

---

**Made with ❤️ for sustainable agriculture and plant health**

⭐ Star this repository if you find it helpful!
