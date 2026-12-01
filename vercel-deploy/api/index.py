import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flask import Flask, request, jsonify
from flask_cors import CORS
from htr_module import preprocess_image, infer_image

app = Flask(__name__)
CORS(app)


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok'})


@app.route('/api/convert', methods=['POST'])
def convert_image_to_text():
    if not request.files or 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    image_file = request.files['image']
    processed_image = preprocess_image(image_file)
    text, probability, corrected = infer_image(processed_image)
    return jsonify({'message': 'Image processed successfully', 'text': text, 'correction': corrected, 'confidence': probability})
