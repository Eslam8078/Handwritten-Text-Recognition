import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from htr_module import preprocess_image, infer_image

app = Flask(__name__)

# Origins are configurable so the deployed frontend can call this API:
# set ALLOWED_ORIGINS="https://your-frontend.vercel.app" (comma separated).
_allowed_origins = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]
CORS(app, origins=_allowed_origins)

@app.route('/convert', methods=['POST'])
def convert_image_to_text():
    # Check if request.files is empty
    if not request.files:
        return jsonify({'error': 'No file uploaded hehe'}), 400

    # Get the uploaded image file
    image_file = request.files['image']

    # Preprocess the image
    processed_image = preprocess_image(image_file)

    # Perform text recognition
    text , probability, corrected= infer_image(processed_image)


    # Return the recognized text
    return jsonify({'message': 'Image processed successfully', 'text': text, 'correction':corrected, 'confidence':probability})

if __name__ == '__main__':
    app.run(debug=True)
