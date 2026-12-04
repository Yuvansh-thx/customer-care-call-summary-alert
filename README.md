# Customer Care Call Summary & Alert (Whisper + LangChain + Streamlit)

Transcribes customer support `.mp3` call recordings (using local **`faster-whisper`** on CPU or **Cloud Whisper API**), analyzes customer sentiment & urgency, and drafts an escalation email alert (with optional SMTP delivery).

## Features
- Built-in sample call recordings (`samples/Call Recording 1.mp3`, `Call Recording 2.mp3`) with audio player preview
- Dual transcription: offline `faster-whisper` (`tiny`/`base`) or Cloud Whisper API (Groq `whisper-large-v3-turbo` / OpenAI `whisper-1`)
- Structured Call Summary, Sentiment/Urgency rating, Action Items, and Email Alert Draft
- Safe environment-based SMTP alerting (replaced legacy hardcoded Zapier keys)

## Run Locally
```bash
ollama pull qwen2.5:1.5b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
