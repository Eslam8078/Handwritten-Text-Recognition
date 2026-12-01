# Handwritten Text Recognition

A **handwritten text recognition (HTR)** system developed as a graduation project at Helwan University. The application combines a React frontend with a Flask backend and a trained recognition model to convert handwritten images into digital text.

## Key Features

- Upload handwritten images from the web interface
- Image preprocessing with OpenCV
- Handwritten text inference through the recognition model
- Confidence score returned by the backend
- Post-processing and text correction with SymSpell
- REST endpoint for image-to-text conversion
- React frontend connected to the Flask API

## Tech Stack

**Frontend**
- React 18
- Axios
- Bootstrap / React-Bootstrap
- React Icons

**Backend & ML**
- Python
- Flask
- TensorFlow
- OpenCV
- NumPy
- SymSpell

## Architecture

```text
React Frontend
      ↓
Flask REST API
      ↓
Image Preprocessing
      ↓
HTR Model Inference
      ↓
Text Correction
      ↓
Recognized Text + Confidence
```

## Project Structure

```text
Handwritten-Text-Recognition/
├── frontend/
│   └── src/
├── backend/
│   ├── flask/
│   │   ├── app.py
│   │   ├── htr_module.py
│   │   └── model/
│   └── requirements.txt
└── README.md
```

## Run Locally

### Backend

```bash
cd backend
pip install -r requirements.txt
cd flask
python app.py
```

### Frontend

Open another terminal:

```bash
cd frontend
npm install
npm start
```

The frontend runs on **http://localhost:3000** by default.

## API

```http
POST /convert
```

Upload an image using the `image` form field. The API returns recognized text, confidence, and corrected text.

## Live Demo

**https://handwritten-text-recognition-eslam14.vercel.app**

The `live-vercel` branch adds `vercel-deploy/`, the same React frontend plus a serverless Python API (`/api/convert`) that runs the same trained model weights with NumPy instead of TensorFlow, so it fits a free hosting tier. Deploy it by setting the Vercel project's root directory to `vercel-deploy`. The model works best on a single, tightly cropped line of handwritten text. The first request after idle may take a few seconds.

## Author

**Eslam Ayman**  
Helwan University — 2024
