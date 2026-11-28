<div align="center">

# BreedsAI

### AI-Powered Animal Breed Identification Platform

**Python · TensorFlow · MobileNetV2 · OpenCV · Flask · SQLite · LLM**

<br>

<img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
<img src="https://img.shields.io/badge/MobileNetV2-CNN-4285F4?style=for-the-badge">
<img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white">
<img src="https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white">
<img src="https://img.shields.io/badge/LLM-AI%20Reports-8A2BE2?style=for-the-badge">

<br><br>

**An intelligent computer vision platform that identifies animal breeds from uploaded images and generates AI-powered reports.**

</div>

---

## Project Overview

**BreedsAI** is an AI-powered animal breed identification platform built using **TensorFlow, MobileNetV2, OpenCV, Flask, SQLite, and Large Language Models**.

The system allows users to upload an animal image, preprocesses the image using OpenCV, performs breed classification using a MobileNetV2-based CNN model, stores prediction information through SQLite, and generates an easy-to-understand AI report based on the prediction.

The project combines **Computer Vision + Deep Learning + Backend Development + Generative AI** into a single web application.

---

## Live UI Preview

<div align="center">

<a href="https://res.cloudinary.com/dmezqpcji/image/upload/v1795881585/Screenshot_2026-11-28_212518_m2jvt1.png">
<img src="https://res.cloudinary.com/dmezqpcji/image/upload/v1795881585/Screenshot_2026-11-28_212518_m2jvt1.png" alt="BreedsAI UI Preview" width="900">
</a>

<br><br>

<b>BreedsAI — Animal Breed Identification Interface</b>

</div>

---

## System Architecture

```text
                    ┌─────────────────────────┐
                    │        User / Client    │
                    │     Upload Animal Image │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │      Flask Web App      │
                    │   Request / Response    │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │      OpenCV Pipeline    │
                    │ Image Resize / Normalize│
                    │      Preprocessing      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   MobileNetV2 CNN Model │
                    │   Transfer Learning     │
                    │  Animal Breed Classifier│
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    Breed Prediction     │
                    │   Class + Confidence    │
                    └────────────┬────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
        ┌─────────────────────┐    ┌─────────────────────┐
        │   SQLite Database   │    │     LLM Engine      │
        │ Predictions / Users │    │ AI Report Generation│
        └─────────────────────┘    └──────────┬──────────┘
                                              │
                                              ▼
                                 ┌─────────────────────────┐
                                 │    Generated Report     │
                                 │ Breed + AI Explanation  │
                                 └────────────┬────────────┘
                                              │
                                              ▼
                                 ┌─────────────────────────┐
                                 │      Flask Web UI       │
                                 │ Prediction + AI Report  │
                                 └─────────────────────────┘
```

---

## How It Works

### 01 — Image Upload

The user uploads an animal image through the Flask web interface.

### 02 — Image Preprocessing

OpenCV processes the uploaded image by performing the required preprocessing before inference.

### 03 — Deep Learning Prediction

The processed image is passed into a **MobileNetV2 CNN model** trained using transfer learning.

### 04 — Breed Classification

The model predicts the most likely animal breed based on the visual features extracted from the image.

### 05 — Prediction Storage

The prediction and relevant user activity are stored in the **SQLite database**.

### 06 — AI Report Generation

The predicted breed information is passed to an **LLM-based report generation layer**, which produces a readable explanation.

### 07 — Result Display

The Flask application displays the predicted breed and generated AI report to the user.

---

## Technology Stack

<div align="center">

### Programming & Backend

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white">
<img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white">

### AI & Machine Learning

<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
<img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white">
<img src="https://img.shields.io/badge/MobileNetV2-4285F4?style=for-the-badge">
<img src="https://img.shields.io/badge/LLM-Generative%20AI-8A2BE2?style=for-the-badge">

### Computer Vision

<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/Image%20Processing-Computer%20Vision-1F6FEB?style=for-the-badge">

### Web

<img src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white">
<img src="https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white">

</div>

---

## Key Features

<table>
<tr>
<td width="50%">

### AI Breed Classification

MobileNetV2-based CNN architecture identifies animal breeds from uploaded images.

</td>

<td width="50%">

### Image Processing

OpenCV preprocessing improves the consistency of images before model inference.

</td>
</tr>

<tr>
<td>

### AI-Generated Reports

An LLM converts prediction results into readable and informative reports.

</td>

<td>

### Prediction Tracking

SQLite stores prediction records and user activity.

</td>
</tr>

<tr>
<td>

### Web Interface

Flask provides a simple web interface for image upload and result visualization.

</td>

<td>

### End-to-End AI Pipeline

Combines computer vision, deep learning, backend APIs, database storage, and generative AI.

</td>
</tr>
</table>

---

## Machine Learning Pipeline

```text
Animal Image
     │
     ▼
Image Upload
     │
     ▼
OpenCV Preprocessing
     │
     ├── Resize
     ├── Normalize
     └── Format Conversion
     │
     ▼
MobileNetV2
     │
     ▼
Feature Extraction
     │
     ▼
CNN Classification
     │
     ▼
Predicted Animal Breed
     │
     ▼
LLM Report Generation
     │
     ▼
Final AI Result
```

---

## MobileNetV2 & Transfer Learning

The project uses **MobileNetV2** as the foundation for the image classification model.

Instead of training a deep CNN completely from scratch, transfer learning is used to leverage previously learned visual representations.

```text
Pretrained MobileNetV2
          │
          ▼
Feature Extraction
          │
          ▼
Custom Classification Layer
          │
          ▼
Animal Breed Classes
          │
          ▼
Prediction
```

This approach provides a lightweight architecture suitable for practical image classification applications.

---

## AI Report Generation

After the model predicts the animal breed, the prediction information is passed to an LLM-based generation layer.

```text
Model Prediction
       │
       ▼
Breed Information
       │
       ▼
LLM Prompt
       │
       ▼
AI Processing
       │
       ▼
Readable Animal Report
```

The generated report transforms the raw model prediction into a more understandable response for the user.

---

## Database Layer

SQLite is used to persist application data.

```text
Flask Application
       │
       ▼
SQLite Database
       │
       ├── User Activity
       ├── Image / Prediction Records
       ├── Predicted Breed
       └── Generated Report
```

This allows the application to maintain prediction history and user activity instead of treating every request as an isolated inference.

---

## Project Structure

```text
BreedsAI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   └── animal_breed_model.h5
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── uploads/
│
├── templates/
│   ├── index.html
│   ├── result.html
│   └── report.html
│
├── database/
│   └── breedsai.db
│
├── utils/
│   ├── preprocessing.py
│   ├── prediction.py
│   └── report_generator.py
│
└── notebooks/
    └── model_training.ipynb
```

> Adjust the folder names above to match your actual repository structure.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/BreedsAI.git

cd BreedsAI
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python app.py
```

The Flask development server will start locally.

Open the application in your browser using the local Flask URL shown in the terminal.

---

## Example Workflow

```text
Upload Image
     ↓
OpenCV Preprocessing
     ↓
MobileNetV2 Inference
     ↓
Breed Prediction
     ↓
SQLite Storage
     ↓
LLM Report Generation
     ↓
Display Result
```

---

## Core Project Highlights

- Built an end-to-end **AI-powered animal breed identification platform**.
- Implemented **MobileNetV2 transfer learning** for image classification.
- Integrated **OpenCV** for image preprocessing.
- Developed the backend using **Flask**.
- Implemented **SQLite** for prediction and user activity storage.
- Integrated **LLM-based report generation**.
- Created a web interface for image upload and AI prediction.
- Combined **Computer Vision, Deep Learning, Backend Engineering, Database Management, and Generative AI** in one application.

---

## Skills Demonstrated

<div align="center">

<img src="https://img.shields.io/badge/Computer%20Vision-5C3EE8?style=flat-square">
<img src="https://img.shields.io/badge/Deep%20Learning-FF6F00?style=flat-square">
<img src="https://img.shields.io/badge/Transfer%20Learning-4285F4?style=flat-square">
<img src="https://img.shields.io/badge/Generative%20AI-8A2BE2?style=flat-square">
<img src="https://img.shields.io/badge/Backend%20Development-000000?style=flat-square">
<img src="https://img.shields.io/badge/REST%20Architecture-1F6FEB?style=flat-square">
<img src="https://img.shields.io/badge/Database%20Integration-003B57?style=flat-square">
<img src="https://img.shields.io/badge/Model%20Deployment-2E7D32?style=flat-square">

</div>

---

## Project Architecture Summary

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | User interface and image upload |
| Backend | Flask | Application logic and request handling |
| Computer Vision | OpenCV | Image preprocessing |
| Deep Learning | TensorFlow / MobileNetV2 | Breed classification |
| Database | SQLite | Prediction and activity storage |
| Generative AI | LLM | AI report generation |
| Deployment | Flask-compatible hosting | Application serving |

---

## Future Improvements

- Add support for more animal species and breeds.
- Improve model accuracy through additional training data.
- Add prediction confidence visualization.
- Introduce authentication and user profiles.
- Add prediction history dashboard.
- Deploy the ML model using a dedicated inference API.
- Add REST API endpoints for external applications.
- Containerize the application using Docker.
- Add cloud database integration.
- Introduce model monitoring and performance tracking.

---

## Author

<div align="center">

### Manoj S

**AI Developer | Computer Vision | Generative AI | Backend Engineering**

Building intelligent applications by combining **AI, Machine Learning, LLMs, and backend engineering**.

</div>

---

<div align="center">

### BreedsAI

**Upload → Analyze → Predict → Generate → Understand**

</div>
