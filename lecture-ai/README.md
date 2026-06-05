# Lecture AI Voice-to-Notes Generator

Production-ready Streamlit application for converting lecture audio, video, or YouTube lectures into transcripts, structured notes, quizzes, flashcards, mind maps, and grounded RAG answers.

## Features

- **Subject-wise Grid System**: Organize and group lectures by Subject. The Dashboard displays subjects in a beautiful grid of card icons, drilling down to subject lectures, and finally to the active workspace.
- **In-Workspace Lecture Management**: Rename and delete lectures directly from the active lecture dashboard. Deleting a lecture cleanly drops SQLite records and deletes its Chroma search collection index.
- **Self-Healing Materials**: Warning banners with "Generate Material" buttons automatically appear for lectures with missing study artifacts, ensuring easy recovery from previous ingestion failures.
- **Robust JSON Generation**: A depth-counting bracket matching parser strips comments and trailing commas to avoid `JSONDecodeError` or `Extra data` errors.
- Upload MP3, WAV, M4A, and MP4 lecture recordings.
- Paste a YouTube URL and use captions first, then audio transcription fallback.
- Transcribe English and Hindi lectures with OpenAI Whisper.
- Generate executive summaries, key concepts, definitions, formulas, exam notes, revision notes, and action items.
- Generate MCQs, true/false questions, short-answer questions, difficulty levels, and answer keys.
- Generate flashcards with CSV and Anki tab-separated exports.
- Build ChromaDB vector indexes with Sentence Transformers embeddings.
- Ask questions that are answered only from retrieved lecture chunks.
- Export notes, quizzes, and flashcards to PDF.
- Compare multiple lectures, search topics, and track lightweight study progress.
- Clean, professional UI layout with Streamlit developer toolbars, deploy bars, and default footers hidden.
- Optional password gate, dark theme, Docker deployment, Render deployment, and Streamlit Cloud deployment.

## Project Structure

```text
lecture-ai/
├── app.py
├── pages/
├── utils/
├── rag/
├── quiz/
├── flashcards/
├── transcription/
├── exports/
├── database/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Setup

Python 3.11 is recommended.

```bash
cd lecture-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Install FFmpeg and ensure it is available on `PATH`. Whisper and YouTube audio extraction need it.

Edit `.env`:

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key
```

For an OpenAI-compatible endpoint:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4o-mini
```

Run locally:

```bash
streamlit run app.py
```

## Notes On Models

- `WHISPER_MODEL=base` is a practical local default. Use `small`, `medium`, or `large` for better quality if your machine can handle it.
- The default embedding model is multilingual and works for English and Hindi.
- Generated answers are constrained by prompts and retrieved lecture context, but always validate critical study material.

## Deployment: Streamlit Cloud

1. Push `lecture-ai` to GitHub.
2. Create a Streamlit Cloud app.
3. Set the app entry point to `app.py`.
4. Add secrets or environment variables:
   - `GEMINI_API_KEY` or `OPENAI_API_KEY`
   - `LLM_PROVIDER`
   - optional `AUTH_ENABLED=true` and `APP_PASSWORD`
5. Add system package support for FFmpeg if your deployment path requires audio/video transcription.

## Deployment: Render

Use the included Dockerfile.

1. Create a new Render Web Service.
2. Choose Docker as the runtime.
3. Set environment variables from `.env.example`.
4. Expose port `8501`.
5. Use persistent disk storage if you want SQLite data and Chroma indexes to survive redeploys.

## Docker

```bash
docker build -t lecture-ai .
docker run --env-file .env -p 8501:8501 lecture-ai
```

## Production Notes

- SQLite stores lecture metadata, transcripts, and generated artifacts.
- ChromaDB stores vector indexes under `chroma_store/`.
- Uploaded files and exports are stored under `data/`.
- For multi-user production, replace the optional password gate with a real auth provider and move file/vector storage to managed infrastructure.
- Keep API keys in environment variables or Streamlit secrets, never in source control.

## Troubleshooting

- Missing FFmpeg: install FFmpeg and restart the terminal.
- Whisper too slow: use `WHISPER_MODEL=tiny` or `base`.
- Gemini/OpenAI errors: verify API key, billing, and selected model.
- Chroma or embedding errors: ensure `torch`, `sentence-transformers`, `langchain-chroma`, and `langchain-huggingface` installed successfully.
