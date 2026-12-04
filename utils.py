import os
import smtplib
from email.message import EmailMessage

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import av
import numpy as np
from faster_whisper import WhisperModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI


def _decode_audio_to_16k_mono(audio_path: str) -> np.ndarray:
    """Decode an audio file into a 16kHz mono float32 numpy array using PyAV."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(audio_path) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def transcribe_local(audio_path: str, model_size: str = "tiny") -> str:
    """Transcribe an audio file locally on CPU using faster-whisper."""
    audio_array = _decode_audio_to_16k_mono(audio_path)
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_array)
    return " ".join(seg.text.strip() for seg in segments if seg.text).strip()


def transcribe_cloud(audio_path: str, api_key: str, base_url: str, whisper_model: str) -> str:
    """Transcribe an audio file using an OpenAI-compatible /audio/transcriptions API (Groq or OpenAI)."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    with open(audio_path, "rb") as audio_file:
        res = client.audio.transcriptions.create(model=whisper_model, file=audio_file)
    return (getattr(res, "text", None) or str(res)).strip()


def build_llm(provider: str, model_name: str, temperature: float, base_url: str, api_key: str = ""):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key, base_url=base_url or None)


def summarize_call_and_draft_alert(transcript: str, llm) -> str:
    """Summarize a customer care transcript and draft an actionable escalation email."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Customer Care QA & Escalation Assistant. Analyze the call transcript "
                "and produce a concise markdown report with these exact sections:\n"
                "### 1. Call Summary\n"
                "### 2. Customer Sentiment & Urgency (Low / Medium / High)\n"
                "### 3. Recommended Action Items\n"
                "### 4. Ready-to-Send Email Alert Draft\n"
                "(Include Subject line and crisp body.)",
            ),
            ("human", "Call Transcript:\n{transcript}"),
        ]
    )
    return (prompt | llm | StrOutputParser()).invoke({"transcript": transcript[:8000]}).strip()


def send_smtp_alert(
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    recipient: str,
    subject: str,
    body: str,
) -> None:
    """Send an optional email alert via SMTP with STARTTLS."""
    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)
