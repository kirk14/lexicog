import os
import json
import uuid
import base64
import io
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

import uvicorn
import fitz  # PyMuPDF
import numpy as np
import scipy.io.wavfile
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

# --- CONFIGURATION ---
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=GROQ_API_KEY)

# MODELS
VISION_MODEL = "llama-3.2-11b-vision-preview"
LOGIC_MODEL = "llama-3.1-8b-instant"

# --- STATE ---
sessions: Dict[str, Dict] = {}
tts_model = None
voice_state = None  # Global locked voice

# --- KYUTAI SETUP ---
try:
    from pocket_tts import TTSModel
    KYUTAI_AVAILABLE = True
except ImportError:
    KYUTAI_AVAILABLE = False

# --- LIFESPAN MANAGER (Fixes Deprecation Warning) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs ONCE when server starts.
    Initializes Kyutai and locks it to 'my_voice.wav'.
    """
    global tts_model, voice_state
    
    if KYUTAI_AVAILABLE:
        print("🎙️ [Kyutai] Initializing TTS Engine...")
        try:
            # 1. Load the Model (Force voice cloning variant)
            # Note: This requires 'huggingface-cli login' to have been run once!
            tts_model = TTSModel.load_model() 
            
            # 2. LOCK THE VOICE
            custom_voice_path = "my_voice.wav"
            
            if os.path.exists(custom_voice_path):
                print(f"🔒 [Kyutai] Found '{custom_voice_path}'. Cloning and locking voice...")
                # This function requires the 'voice cloning' weights.
                voice_state = tts_model.get_state_for_audio_prompt(custom_voice_path)
                print("✅ [Kyutai] Voice successfully cloned and locked.")
            else:
                print(f"⚠️ [Kyutai] '{custom_voice_path}' NOT FOUND in backend folder!")
                print("   -> Using fallback voice 'Alba' (Cloning skipped).")
                voice_state = tts_model.get_state_for_audio_prompt("hf://kyutai/tts-voices/alba-mackenna/casual.wav")

        except Exception as e:
            print("\n❌ [Kyutai] Error loading voice!")
            print(f"   Error Details: {e}")
            print("   SOLUTION: Run 'huggingface-cli login' in terminal if you haven't yet.\n")
    
    yield
    # Cleanup (if needed) goes here
    print("🛑 Shutting down.")

app = FastAPI(title="Lexicognition (Final)", version="15.0.0", lifespan=lifespan)

# --- Pydantic Models ---
class UploadResponse(BaseModel):
    session_id: str
    first_question: str
    total_questions: int
    extraction_method: str

class VoiceAnswerResponse(BaseModel):
    score: int
    feedback: str
    is_correct: bool
    next_question: Optional[str]
    transcription: str
    completed: bool

# --- CORE FUNCTIONS ---

def encode_image(pix):
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode('utf-8')

async def smart_pdf_extract(file_path: str) -> dict:
    print(f"📄 [Extract] Processing {file_path}...")
    full_text = ""
    method_used = "Native Text (Fast)"
    doc = fitz.open(file_path)
    pages_to_scan = list(enumerate(doc))[:10]
    
    for i, page in pages_to_scan:
        text = page.get_text()
        if len(text.strip()) > 50:
            full_text += f"\n--- Page {i+1} ---\n{text}"
            print(f"   ✅ Page {i+1}: Read natively.")
            continue
            
        print(f"   ⚠️ Page {i+1}: No text. Switching to Vision AI...")
        method_used = "Groq Vision (OCR)"
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        base64_img = encode_image(pix)
        
        try:
            chat = client.chat.completions.create(
                messages=[{"role": "user", "content": [{"type": "text", "text": "Extract text."}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}}]}],
                model=VISION_MODEL,
            )
            full_text += f"\n--- Page {i+1} ---\n{chat.choices[0].message.content}"
        except: continue

    return {"text": full_text, "method": method_used}

def fast_logic(system_prompt: str, user_prompt: str, json_mode: bool = True):
    try:
        completion = client.chat.completions.create(
            model=LOGIC_MODEL,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            response_format={"type": "json_object"} if json_mode else None,
            temperature=0.3
        )
        return json.loads(completion.choices[0].message.content)
    except: return {}

# --- ENDPOINTS ---

@app.get("/get-question-audio")
async def get_question_audio(text: str):
    """Returns the question spoken in YOUR locked voice."""
    if not tts_model or not voice_state:
        raise HTTPException(503, "TTS not initialized. Check server logs.")
    
    audio_tensor = tts_model.generate_audio(voice_state, text)
    audio_np = audio_tensor.numpy()
    buffer = io.BytesIO()
    scipy.io.wavfile.write(buffer, tts_model.sample_rate, audio_np)
    buffer.seek(0)
    
    return StreamingResponse(buffer, media_type="audio/wav")

@app.post("/submit-voice-answer", response_model=VoiceAnswerResponse)
async def submit_voice_answer(session_id: str, file: UploadFile = File(...)):
    sess = sessions.get(session_id)
    if not sess: raise HTTPException(404, "Session not found")
    
    # 1. Transcribe
    print("👂 Listening...")
    audio_bytes = await file.read()
    try:
        transcription = client.audio.transcriptions.create(
            file=(file.filename, audio_bytes),
            model="whisper-large-v3", 
            response_format="json",
            language="en"
        )
        user_text = transcription.text
        print(f"   📝 Heard: {user_text}")
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {str(e)}")

    # 2. Evaluate
    if sess["idx"] >= len(sess["questions"]):
        return {"score": 0, "feedback": "Done", "is_correct": True, "next_question": None, "transcription": user_text, "completed": True}

    current_q = sess["questions"][sess["idx"]]
    sys_prompt = "Grade 1-10. Check correctness. Brief feedback. JSON: {\"score\": int, \"is_correct\": bool, \"feedback\": \"string\"}"
    user_prompt = f"Ctx: {sess['text'][:5000]}\nQ: {current_q}\nA: {user_text}"
    
    eval_data = fast_logic(sys_prompt, user_prompt)
    
    sess["score"] += eval_data.get("score", 0)
    sess["idx"] += 1
    next_q = sess["questions"][sess["idx"]] if sess["idx"] < len(sess["questions"]) else None
    
    return {
        "score": eval_data.get("score", 0),
        "feedback": eval_data.get("feedback", "Processed"),
        "is_correct": eval_data.get("is_correct", False),
        "next_question": next_q,
        "transcription": user_text,
        "completed": next_q is None
    }

@app.post("/upload-paper", response_model=UploadResponse)
async def upload_paper(file: UploadFile = File(...)):
    session_id = str(uuid.uuid4())
    temp_filename = f"temp_{session_id}.pdf"
    with open(temp_filename, "wb") as buffer: buffer.write(await file.read())
    
    try:
        result = await smart_pdf_extract(temp_filename)
        clean_text = result["text"][:25000]
        if len(clean_text) < 100: raise HTTPException(500, "PDF empty?")

        data = fast_logic("Gen 5 short, hard questions. JSON: {\"questions\": [\"Q1\", ...]}", f"Text: {clean_text}")
        questions = data.get("questions", ["Explain the paper."])
        
        sessions[session_id] = {"text": clean_text, "questions": questions, "idx": 0, "score": 0}
        
        return {
            "session_id": session_id,
            "first_question": questions[0],
            "total_questions": len(questions),
            "extraction_method": result["method"]
        }
    finally:
        if os.path.exists(temp_filename): os.remove(temp_filename)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)