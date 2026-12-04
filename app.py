import glob
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from utils import (
    build_llm,
    send_smtp_alert,
    summarize_call_and_draft_alert,
    transcribe_cloud,
    transcribe_local,
)

load_dotenv()

LOCAL_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "whisper_model": "whisper-large-v3-turbo",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "whisper_model": "whisper-1",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "whisper_model": "whisper-1",
        "suggested_models": [],
    },
}


def get_setting(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


st.set_page_config(page_title="Customer Care Call Summary", page_icon="🎧", layout="wide")
st.title("🎧 Customer Care Call Summary & Alert")
st.caption("Transcribe customer support .mp3 recordings, analyze sentiment & urgency, and generate escalation email alerts.")

if "call_transcript" not in st.session_state:
    st.session_state.call_transcript = ""
if "call_report" not in st.session_state:
    st.session_state.call_report = ""

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = provider_options.index(default_provider) if default_provider in provider_options else 0

with st.sidebar:
    st.subheader("1. Transcription Engine")
    stt_mode = st.radio(
        "Whisper Mode",
        ["Local (faster-whisper CPU)", "Cloud Whisper API (Groq / OpenAI)"],
    )
    local_whisper_size = "tiny"
    whisper_model = "whisper-large-v3-turbo"
    if stt_mode == "Local (faster-whisper CPU)":
        local_whisper_size = st.selectbox("Whisper Model Size", ["tiny", "base"], index=0)
    else:
        whisper_model = st.text_input("Cloud Whisper Model", value="whisper-large-v3-turbo")

    st.divider()
    st.subheader("2. Summarization LLM")
    provider = st.radio("LLM Provider", provider_options, index=provider_index)
    api_key = ""
    base_url = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "qwen2.5:1.5b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input("Ollama Base URL", value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"))
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input("API Key", value=get_setting("OPENAI_API_KEY", ""), type="password")
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    if stt_mode != "Local (faster-whisper CPU)" and not api_key:
        api_key = st.text_input(
            "Whisper API Key (Groq / OpenAI)",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )

    st.divider()
    st.subheader("3. Audio Source")
    uploaded_audio = st.file_uploader("Upload call recording (.mp3/.wav/.m4a)", type=["mp3", "wav", "m4a"])
    sample_files = sorted(glob.glob("samples/*.mp3"))
    selected_sample = None
    if not uploaded_audio and sample_files:
        selected_sample = st.selectbox("Or pick a sample recording", sample_files)

audio_path = None
audio_label = ""
if uploaded_audio is not None:
    suffix = os.path.splitext(uploaded_audio.name)[1] or ".mp3"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_audio.getbuffer())
    tmp.close()
    audio_path = tmp.name
    audio_label = uploaded_audio.name
elif selected_sample:
    audio_path = selected_sample
    audio_label = os.path.basename(selected_sample)

if audio_path:
    st.markdown(f"**Selected Recording:** `{audio_label}`")
    st.audio(audio_path)

if st.button("🎙️ Transcribe & Generate Alert Summary", type="primary", use_container_width=True):
    if not audio_path:
        st.warning("Upload an audio file or pick a sample recording in the sidebar.")
    elif (stt_mode != "Local (faster-whisper CPU)" or provider != "Ollama (Local / Remote)") and not api_key.strip():
        st.warning("Please enter your API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner("Transcribing call audio..."):
                if stt_mode == "Local (faster-whisper CPU)":
                    transcript = transcribe_local(audio_path, model_size=local_whisper_size)
                else:
                    stt_url = base_url.strip() or "https://api.groq.com/openai/v1"
                    transcript = transcribe_cloud(audio_path, api_key.strip(), stt_url, whisper_model.strip())
                st.session_state.call_transcript = transcript

            llm = build_llm(provider, model_name.strip(), 0.0, base_url.strip(), api_key.strip())
            with st.spinner(f"Analyzing transcript and drafting alert with {model_name}..."):
                st.session_state.call_report = summarize_call_and_draft_alert(transcript, llm)
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

if st.session_state.call_transcript:
    with st.expander("Call Transcript", expanded=True):
        st.write(st.session_state.call_transcript)

if st.session_state.call_report:
    st.subheader("Call Analysis & Email Alert Draft")
    st.markdown(st.session_state.call_report)
    st.download_button(
        "⬇️ Download Summary Report (.md)",
        data=f"# Call Summary ({audio_label})\n\n## Transcript\n{st.session_state.call_transcript}\n\n{st.session_state.call_report}\n",
        file_name="call_summary_alert.md",
        mime="text/markdown",
    )

    with st.expander("Optional: Send Email Alert via SMTP"):
        smtp_host = st.text_input("SMTP Host", value=get_setting("SMTP_HOST", "smtp.gmail.com"))
        smtp_port = st.number_input("SMTP Port", value=int(get_setting("SMTP_PORT", "587")))
        smtp_user = st.text_input("Sender Email", value=get_setting("SMTP_USER", ""))
        smtp_pass = st.text_input("SMTP App Password", value=get_setting("SMTP_PASSWORD", ""), type="password")
        recipient = st.text_input("Recipient Email", value=get_setting("ALERT_RECIPIENT", ""))
        if st.button("Send Alert Email"):
            if not all([smtp_host, smtp_user, smtp_pass, recipient]):
                st.warning("Fill in all SMTP fields first.")
            else:
                try:
                    send_smtp_alert(
                        smtp_host,
                        int(smtp_port),
                        smtp_user,
                        smtp_pass,
                        recipient,
                        f"Customer Care Call Alert: {audio_label}",
                        st.session_state.call_report,
                    )
                    st.success(f"Email alert sent to {recipient}!")
                except Exception as exc:
                    st.error(f"SMTP send failed: {exc}")
