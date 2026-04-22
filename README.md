# AutoStream Social-to-Lead Agentic Workflow

This project implements an AI-powered agentic workflow for **AutoStream**, designed to identify user intent, provide information via RAG, and capture leads for high-intent users.

## Features
- **Intent Identification:** Automatically distinguishes between greetings, product inquiries, and sign-up intent.
- **RAG with Document Chunking:** Uses **FAISS** and **Gemini Embeddings** to retrieve specific chunks of information from `knowledge_base.json` for high-precision answers.
- **Tool Execution:** Collects Name, Email, and Creator Platform before executing a mock lead capture function.
- **Memory:** Remembers conversation history across multiple turns using LangGraph's checkpointing.
- **Real-time TTS:** Integrated text-to-speech using **gTTS** (Google Text-to-Speech).
- **Modern UI:** A beautiful, responsive dark-mode chat interface.

## Tech Stack
- **Language:** Python 3.9+
- **Framework:** LangGraph / LangChain
- **LLM:** Gemini 2.0 Flash Lite (Preview)
- **Vector Store:** FAISS (Facebook AI Similarity Search)
- **Frontend:** Flask with a Vanilla JS/CSS dashboard
- **TTS:** gTTS

## Setup Instructions

1. **Clone the repository** (if you've downloaded it).
2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   OPENAI_API_KEY=your_openai_api_key
   ```
5. **Run the application:**
   ```bash
   python app.py
   ```
6. **Access the UI:**
   Open [http://127.0.0.1:5001](http://127.0.0.1:5001) in your browser.

## Documentation
- [Architecture Breakdown](architecture.md)
- [WhatsApp Integration Plan](whatsapp_integration.md)
