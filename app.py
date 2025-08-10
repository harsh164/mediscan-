import os
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import torch
from textblob import TextBlob
import spacy
import requests

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load spaCy model once
nlp = spacy.load("en_core_web_sm")

# IBM Watsonx API config (replace with your keys)
API_KEY = "uy1W-QFxgeInQ8k59GmVYaNx9Wl_OyuAmqtoKQ3DnVhe"
PROJECT_ID = "065f404e-e927-4fd2-8d87-0559f5394d83"
WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
MODEL_ID = "ibm/granite-13b-instruct-v2"

def get_access_token(api_key):
    response = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={"apikey": api_key.strip(), "grant_type": "urn:ibm:params:oauth:grant-type:apikey"},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    if response.status_code != 200:
        raise Exception(f"Failed to get access token: {response.text}")
    return response.json()["access_token"]

def classify_image(image_path):
    model_name = "google/vit-base-patch16-224"
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(model_name)
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    return model.config.id2label[predicted_class_idx]

def correct_spelling(text):
    return str(TextBlob(text).correct())

def build_conversation_prompt(symptom, image_label):
    instructions = """
You are Dr. Watson, a compassionate and knowledgeable healthcare assistant who chats naturally with patients.

Rules:
- Provide empathetic and clear medical advice.
- List possible causes, home care tips, and when to seek medical care.
- Never give a definitive diagnosis or prescribe medications.
- Ask gentle follow-up questions to understand symptoms better.
- Always respond in a friendly, conversational way.
- Incorporate image classification info into your advice when relevant.

Patient symptom description: "{symptom}"
Image classification suggests: "{image_label}"

Dr. Watson:
"""
    return instructions.format(symptom=symptom, image_label=image_label)

def query_watsonx(prompt, access_token):
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}"
    }
    body = {
        "input": prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 600,
            "min_new_tokens": 0,
            "repetition_penalty": 1
        },
        "model_id": MODEL_ID,
        "project_id": PROJECT_ID
    }
    response = requests.post(f"{WATSONX_URL}/ml/v1/text/generation?version=2023-05-29",
                             headers=headers, json=body)
    if response.status_code != 200:
        raise Exception(f"Error from Watsonx API: {response.text}")
    data = response.json()
    return data.get("results", [{}])[0].get("generated_text", "").strip()

@app.route('/api/chat', methods=['POST'])
def chat():
    if 'image' not in request.files or 'symptom' not in request.form:
        return jsonify({"error": "Missing image or symptom description"}), 400

    image_file = request.files['image']
    symptom = request.form['symptom'].strip()
    if image_file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filename = secure_filename(image_file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    image_file.save(filepath)

    try:
        # Classify image
        image_label = classify_image(filepath)

        # Correct spelling in symptom
        corrected_symptom = correct_spelling(symptom)

        # Build prompt for AI
        prompt = build_conversation_prompt(corrected_symptom, image_label)

        # Get access token
        access_token = get_access_token(API_KEY)

        # Query Watsonx for advice
        reply = query_watsonx(prompt, access_token)

        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Serve the HTML front-end from root
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

if __name__ == '__main__':
    app.run(debug=True)
