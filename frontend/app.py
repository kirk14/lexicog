import streamlit as st
import requests
import json
import time
from streamlit_mic_recorder import mic_recorder

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Lexicognition AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Backend URL
API_URL = "http://localhost:8000"

# --- CUSTOM CSS (THEMING) ---
# This mimics the Shadcn/Tailwind aesthetic from your React component
st.markdown("""
<style>
    /* Global Background */
    .stApp {
        background-color: #0f172a; /* Slate 950 */
        color: #e2e8f0; /* Slate 200 */
    }

    /* Card Styling (Mimicking DisplayCard) */
    .display-card {
        background-color: rgba(30, 41, 59, 0.7); /* Slate 800 with opacity */
        border: 2px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(8px);
        transition: transform 0.3s ease, border-color 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .display-card:hover {
        border-color: rgba(255, 255, 255, 0.3);
        transform: translateY(-5px);
    }

    /* Active Card Highlight */
    .card-active {
        border-color: #3b82f6; /* Blue 500 */
        background-color: rgba(30, 41, 59, 0.9);
        box-shadow: 0 10px 30px -10px rgba(59, 130, 246, 0.5);
    }

    /* Typography */
    .card-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #60a5fa; /* Blue 400 */
        margin-bottom: 0.5rem;
    }

    .card-desc {
        font-size: 1rem;
        color: #f1f5f9;
        margin-bottom: 1rem;
    }

    .card-meta {
        font-size: 0.875rem;
        color: #94a3b8; /* Slate 400 */
    }

    /* Upload Box Styling */
    .upload-area {
        border: 2px dashed #475569;
        border-radius: 12px;
        padding: 40px;
        text-align: center;
        background-color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# --- STATE MANAGEMENT ---
if 'session_id' not in st.session_state:
    st.session_state.session_id = None
if 'questions' not in st.session_state:
    st.session_state.questions = []
if 'current_idx' not in st.session_state:
    st.session_state.current_idx = 0
if 'history' not in st.session_state:
    st.session_state.history = [] # Stores {q: str, a: str, score: int, feedback: str}
if 'is_completed' not in st.session_state:
    st.session_state.is_completed = False
if 'audio_key' not in st.session_state:
    st.session_state.audio_key = 0 # To force audio player refresh

# --- API HELPER FUNCTIONS ---

def upload_pdf(file):
    try:
        files = {"file": (file.name, file, "application/pdf")}
        res = requests.post(f"{API_URL}/upload-paper", files=files)
        if res.status_code == 200:
            data = res.json()
            st.session_state.session_id = data['session_id']
            # Initialize with the first question
            st.session_state.questions = [data['first_question']]
            st.session_state.total_questions = data['total_questions']
            return True
        return False
    except Exception as e:
        st.error(f"Connection Error: {e}")
        return False

def submit_text_answer(answer_text):
    if not answer_text: return
    
    payload = {
        "session_id": st.session_state.session_id,
        "answer_text": answer_text
    }
    
    try:
        res = requests.post(f"{API_URL}/submit-answer", json=payload)
        process_response(res)
    except Exception as e:
        st.error(f"Error: {e}")

def submit_audio_answer(audio_bytes):
    if not audio_bytes: return

    files = {
        "file": ("recording.wav", audio_bytes, "audio/wav")
    }
    params = {"session_id": st.session_state.session_id}
    
    try:
        res = requests.post(f"{API_URL}/submit-voice-answer", params=params, files=files)
        process_response(res)
    except Exception as e:
        st.error(f"Error: {e}")

def process_response(res):
    if res.status_code == 200:
        data = res.json()
        
        # Save to history
        current_q = st.session_state.questions[st.session_state.current_idx]
        user_ans = data.get('transcription', 'Text Answer')
        
        st.session_state.history.append({
            "question": current_q,
            "answer": user_ans,
            "score": data['score'],
            "feedback": data['feedback'],
            "correct": data['is_correct']
        })

        if data['completed']:
            st.session_state.is_completed = True
        elif data['next_question']:
            st.session_state.questions.append(data['next_question'])
            st.session_state.current_idx += 1
            st.session_state.audio_key += 1 # Refresh audio player
            st.rerun()

# --- UI LAYOUT ---

def main():
    st.title("🎓 Lexicognition AI")
    st.caption("The Techno-Management Viva Examiner")

    # --- PHASE 1: UPLOAD ---
    if not st.session_state.session_id:
        st.markdown("<div class='upload-area'>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload Research Paper (PDF)", type="pdf")
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded_file:
            with st.spinner("Analyzing Paper & Generating Questions..."):
                if upload_pdf(uploaded_file):
                    st.rerun()

    # --- PHASE 2: INTERVIEW ---
    else:
        # Layout: Left (Cards/History), Right (Current Interaction)
        col1, col2 = st.columns([1, 1.5], gap="large")

        with col1:
            st.subheader("📝 Question Stack")
            
            # 1. Render History Cards (Completed)
            for idx, item in enumerate(st.session_state.history):
                st.markdown(f"""
                <div class='display-card' style='opacity: 0.6;'>
                    <div class='card-title'>Question {idx + 1} ✅</div>
                    <div class='card-desc'>{item['question']}</div>
                    <div class='card-meta'>Score: {item['score']}/10 • {item['feedback']}</div>
                </div>
                """, unsafe_allow_html=True)

            # 2. Render Active Card (If not done)
            if not st.session_state.is_completed:
                current_q = st.session_state.questions[st.session_state.current_idx]
                st.markdown(f"""
                <div class='display-card card-active'>
                    <div class='card-title'>Question {st.session_state.current_idx + 1} (Active)</div>
                    <div class='card-desc'>{current_q}</div>
                    <div class='card-meta'>Waiting for answer...</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.subheader("🎤 Interaction Zone")

            if st.session_state.is_completed:
                st.success("🎉 Interview Completed!")
                final_score = sum(h['score'] for h in st.session_state.history)
                st.metric("Final Viva Score", f"{final_score} / {len(st.session_state.history) * 10}")
                if st.button("Start New Session"):
                    st.session_state.clear()
                    st.rerun()
            else:
                current_q = st.session_state.questions[st.session_state.current_idx]
                
                # --- AUDIO PLAYER (TTS) ---
                # Fetches audio from backend for the current question
                try:
                    audio_url = f"{API_URL}/get-question-audio?text={current_q}"
                    st.audio(audio_url, format="audio/wav")
                except:
                    st.warning("TTS Audio unavailable")

                st.divider()

                # --- INPUT TABS ---
                tab_mic, tab_text = st.tabs(["🎙️ Voice Answer", "⌨️ Text Answer"])

                with tab_mic:
                    st.write("Click to record your answer:")
                    audio = mic_recorder(
                        start_prompt="Start Recording",
                        stop_prompt="Stop & Submit",
                        key=f"recorder_{st.session_state.current_idx}"
                    )
                    
                    if audio:
                        with st.spinner("Transcribing & Grading..."):
                            submit_audio_answer(audio['bytes'])
                            st.rerun()

                with tab_text:
                    with st.form(key=f"text_form_{st.session_state.current_idx}"):
                        text_input = st.text_area("Type your answer here:", height=100)
                        submit_btn = st.form_submit_button("Submit Answer")
                        if submit_btn:
                            with st.spinner("Grading..."):
                                submit_text_answer(text_input)
                                st.rerun()

if __name__ == "__main__":
    main()