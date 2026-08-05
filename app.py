import os
import time
import io
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from google import genai
from gtts import gTTS

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rag_pipeline import CHROMA_PATH, load_and_process_data, build_vector_db

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Page Configuration
st.set_page_config(
    page_title="Amazon AI Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 🎨 HIGH-CONTRAST MODERN DARK GLASSMORPHISM STYLING ---
bg_image_url = "https://images.unsplash.com/photo-1618005182384-a83a8bd57fbe?q=80&w=2000&auto=format&fit=crop"

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Outfit:wght@600;700&display=swap');

    html, body, [class*="st-"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}

    .stApp {{
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.75) 0%, rgba(15, 23, 42, 0.88) 100%), 
                    url('{bg_image_url}');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    /* HIDE STREAMLIT HEADER & SIDEBAR TOGGLE ARROW BUTTON */
    header[data-testid="stHeader"] {{
        display: none !important;
    }}
    [data-testid="stSidebarCollapseButton"] {{
        display: none !important;
    }}
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}

    /* FORCE SIDEBAR TO STAY OPEN & FULLY VISIBLE */
    [data-testid="stSidebar"] {{
        background: rgba(15, 23, 42, 0.85) !important;
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255, 255, 255, 0.15);
        transform: none !important;
        visibility: visible !important;
        min-width: 320px !important;
    }}

    /* CHAT MESSAGE CONTAINERS */
    [data-testid="stChatMessage"] {{
        background: rgba(30, 41, 59, 0.85) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 12px !important;
        padding: 18px !important;
        margin-bottom: 14px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }}

    /* HIGH-CONTRAST TEXT STYLING INSIDE MESSAGES */
    [data-testid="stChatMessage"] p, 
    [data-testid="stChatMessage"] span, 
    [data-testid="stChatMessage"] div,
    [data-testid="stChatMessage"] li {{
        color: #FFFFFF !important;
        font-size: 1.02rem !important;
        line-height: 1.6 !important;
        font-weight: 400 !important;
    }}

    [data-testid="stChatMessage"] strong {{
        color: #FFB703 !important;
    }}

    /* Title Styling */
    .brand-header {{
        font-family: 'Outfit', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 2px;
        margin-top: -10px;
        text-shadow: 0 2px 8px rgba(0,0,0,0.5);
    }}

    .brand-subtext {{
        color: #CBD5E1;
        font-size: 1.05rem;
        font-weight: 500;
        margin-bottom: 25px;
    }}

    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {{
        color: #FFFFFF !important;
    }}

    /* Source Cards Styling */
    .source-card {{
        background: rgba(15, 23, 42, 0.8);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-left: 4px solid #FF9900;
        border-radius: 10px;
        padding: 16px;
        margin-top: 10px;
        margin-bottom: 12px;
    }}

    .source-title {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.1rem;
        font-weight: 600;
        color: #FFFFFF !important;
        margin-bottom: 6px;
    }}

    .source-meta {{
        font-size: 0.9rem;
        color: #E2E8F0 !important;
        margin-bottom: 10px;
    }}

    .amazon-btn {{
        display: inline-block;
        background: #FF9900;
        color: #0F172A !important;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 6px 14px;
        border-radius: 6px;
        text-decoration: none !important;
        transition: background 0.2s ease;
    }}

    .amazon-btn:hover {{
        background: #E68A00;
    }}

    .streamlit-expanderHeader {{
        background: rgba(15, 23, 42, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }}
    </style>
""", unsafe_allow_html=True)

# Main Title & Subtitle
st.markdown('<div class="brand-header">🛒 Amazon Shopping Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="brand-subtext">AI-Powered Product Recommendations, Reviews & Comparisons</div>', unsafe_allow_html=True)

# Initialize Gemini Client
client = None
if api_key:
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        st.error(f"Error initializing Gemini Client: {e}")
else:
    st.warning("⚠️ `GEMINI_API_KEY` not found in `.env`. Please add your key to enable AI features.")

# --- 🔊 TEXT-TO-SPEECH HELPER FUNCTION ---
def generate_audio(text):
    """Converts input text into spoken MP3 bytes using gTTS."""
    try:
        # Clean special markdown symbols so TTS reads smoothly
        clean_text = text.replace("*", "").replace("#", "").replace("`", "")
        tts = gTTS(text=clean_text, lang="en", slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp.getvalue()
    except Exception as e:
        st.error(f"Error generating audio: {e}")
        return None

# --- 💬 CHAT SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {}

# --- ⚙️ SIDEBAR (ONLY CHAT MANAGEMENT) ---
with st.sidebar:
    st.markdown("## 💬 Chat Management")
    st.markdown("---")
    
    col_new, col_clear = st.columns(2)
    
    with col_new:
        if st.button("➕ New Chat", use_container_width=True):
            if st.session_state.messages:
                first_msg = st.session_state.messages[0]["content"][:20] if st.session_state.messages else "Chat"
                session_name = f"Chat: {first_msg}..."
                st.session_state.chat_sessions[session_name] = st.session_state.messages
            
            st.session_state.messages = []
            st.rerun()

    with col_clear:
        if st.button("🗑️ Clear Current", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # View Past Chat Sessions
    if st.session_state.chat_sessions:
        st.markdown("#### 📜 Saved Conversations")
        selected_session = st.selectbox(
            "Select past conversation:",
            options=list(st.session_state.chat_sessions.keys()),
            key="selected_past_chat"
        )
        
        col_load, col_del = st.columns(2)
        with col_load:
            if st.button("📂 Load", use_container_width=True):
                st.session_state.messages = st.session_state.chat_sessions[selected_session]
                st.rerun()
                
        with col_del:
            if st.button("❌ Delete", use_container_width=True):
                del st.session_state.chat_sessions[selected_session]
                st.rerun()

    st.markdown("---")
    if st.button("🔥 Delete ALL History", type="primary", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_sessions = {}
        st.rerun()


# Helper function to perform RAG retrieval and answer generation
def generate_rag_response(user_query):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_model)
    
    retrieved_docs = vector_db.similarity_search(user_query, k=3)
    
    context = ""
    sources = []
    for doc in retrieved_docs:
        context += f"\n---\n{doc.page_content}\n"
        sources.append(doc.metadata)
        
    prompt = f"""
You are a helpful and honest Amazon Shopping Assistant.
Answer the user's question accurately using ONLY the provided Amazon product contexts and buyer reviews below.
If you don't know the answer or if the contexts don't contain enough information, state that clearly.

Contexts:
{context}

User Question: {user_query}

Provide a concise, helpful response with key pros/cons, pricing recommendations, or product comparisons if requested:
"""

    answer_text = ""
    models_to_try = [
        "gemini-1.5-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-1.5-pro"
    ]
    
    if client:
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                answer_text = response.text
                if answer_text:
                    break
            except Exception as e:
                if "429" in str(e):
                    time.sleep(2)
                continue
                    
        if not answer_text:
            answer_text = (
                "⚠️ **API Quota Limit:** You've temporarily reached the free quota limit for Gemini requests. "
                "Please wait 1 minute before asking another query.\n\n"
                "**Here are the top retrieved product contexts directly from your dataset:**\n" + context
            )
    else:
        answer_text = "API Key missing. Showing retrieved contexts only:\n\n" + context

    return answer_text, sources


# Helper function to render sources
def render_sources(sources):
    if sources:
        with st.expander("📌 View Referenced Source Products & Reviews"):
            for src in sources:
                p_name = src.get('product_name', 'Unknown Product')
                price = src.get('discounted_price', 'N/A')
                rating = src.get('rating', 'N/A')
                link = src.get('product_link', '#')
                
                link_html = f'<a href="{link}" target="_blank" class="amazon-btn">View on Amazon ↗</a>' if link != '#' else ''

                st.markdown(f"""
                <div class="source-card">
                    <div class="source-title">{p_name}</div>
                    <div class="source-meta">
                        🏷️ <strong>Price:</strong> <span style="color:#34D399; font-weight:700;">{price}</span> &nbsp;•&nbsp; 
                        ⭐ <strong>Rating:</strong> <span style="color:#FBBF24; font-weight:700;">{rating}</span>
                    </div>
                    {link_html}
                </div>
                """, unsafe_allow_html=True)


# Display Chat History with matching dark-grey backgrounds, custom icons & audio player
for message in st.session_state.messages:
    avatar = "👤" if message["role"] == "user" else "🛒"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        
        # Display Audio Player for Assistant Messages if audio exists
        if message["role"] == "assistant" and "audio" in message and message["audio"]:
            st.audio(message["audio"], format="audio/mp3")

        if "sources" in message:
            render_sources(message["sources"])

# User Input Box
if user_prompt := st.chat_input("Ask about cables, earphone battery life, USB chargers, discounts..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🛒"):
        with st.spinner("Searching product catalog & generating audio response..."):
            ai_response, source_docs = generate_rag_response(user_prompt)
            audio_data = generate_audio(ai_response)
            
            st.markdown(ai_response)
            
            if audio_data:
                st.audio(audio_data, format="audio/mp3")
                
            render_sources(source_docs)
            
    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_response,
        "audio": audio_data,
        "sources": source_docs
    })