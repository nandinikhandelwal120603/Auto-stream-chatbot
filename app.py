from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from agent import run_agent
import os
import edge_tts
from dotenv import load_dotenv
import io
import asyncio

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)

@app.route("/")
def index():
    return send_file("static/index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message")
    thread_id = data.get("thread_id", "default")
    
    response_text = run_agent(user_message, thread_id)
    
    return jsonify({"response": response_text})

@app.route("/tts", methods=["POST"])
async def tts():
    data = request.json
    text = data.get("text")
    
    if not text:
        return "No text provided", 400
    
    try:
        # Using edge-tts for high-quality, human-like voice
        voice = "en-US-AvaMultilingualNeural"
        communicate = edge_tts.Communicate(text, voice)
        
        fp = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                fp.write(chunk["data"])
        
        fp.seek(0)
        
        return send_file(
            fp,
            mimetype="audio/mpeg"
        )
    except Exception as e:
        print(f"TTS Error: {e}")
        return str(e), 500

if __name__ == "__main__":
    app.run(debug=True, port=5010)
