# Lecture AI Voice-to-Notes Generator

A production-ready Streamlit application that converts lecture audio, video, or YouTube lectures into structured transcripts, organized notes, quizzes, flashcards, mind maps, and grounded RAG (Retrieval-Augmented Generation) answers.

---

## 🎯 Problem Statement

Students and professionals often spend countless hours manually transcribing lectures, taking notes, and creating study materials. Traditional note-taking is tedious, prone to missing key details, and doesn't inherently test the learner's comprehension. Furthermore, existing AI tools are often fragmented—requiring separate platforms for transcription, summarization, quiz generation, and querying.

## 💡 Solution

**Lecture AI** is a unified, all-in-one AI-powered workspace designed to automate the entire study pipeline. By simply uploading an audio/video file or pasting a YouTube link, the application automatically:
1. Extracts and transcribes the audio.
2. Generates comprehensive study artifacts (executive summaries, formulas, action items).
3. Creates interactive quizzes (MCQs, True/False) and Anki-compatible flashcards.
4. Indexes the lecture content for instant, grounded Q&A (RAG), ensuring answers strictly rely on the lecture material.

---

## 🛠️ Tech Stack Used

- **Frontend/UI**: [Streamlit](https://streamlit.io/) (with custom styling and a grid-based dashboard)
- **Transcription**: [OpenAI Whisper](https://github.com/openai/whisper) (Audio/Video to Text)
- **LLM Engine**: Google Gemini (default: `gemini-1.5-flash`) or OpenAI API (`gpt-4o-mini`) via robust JSON parsing
- **RAG & Embeddings**:
  - Vector Store: [ChromaDB](https://www.trychroma.com/)
  - Embeddings: [Sentence Transformers](https://sbert.net/) (`paraphrase-multilingual-MiniLM-L12-v2`)
  - Orchestration: [LangChain](https://python.langchain.com/) (langchain-chroma, langchain-huggingface)
- **Database**: SQLite (Metadata, Transcripts, Study Artifacts)
- **Media Processing**: FFmpeg & yt-dlp (YouTube audio extraction)
- **Containerization**: Docker

---

## 🧠 Approach & Architecture

Our holistic approach covers the entire pipeline from raw media ingestion to interactive retrieval:

1. **Ingestion & Transcription**: 
   - Accepts diverse formats (MP3, MP4, WAV, M4A) or YouTube URLs.
   - Extracts audio via FFmpeg and processes it through the local Whisper model for highly accurate, multilingual transcriptions (English/Hindi).
2. **Artifact Generation (LLM)**: 
   - Uses advanced prompt engineering to instruct the LLM (Gemini or OpenAI) to generate structured JSON outputs.
   - A depth-counting bracket matching parser ensures reliable JSON extraction, stripping out unwanted Markdown or conversational text, which prevents `JSONDecodeError`s.
3. **Chunking & Indexing (RAG)**: 
   - Transcripts are split into overlapping chunks (default: 900 characters, 140 overlap) using `RecursiveCharacterTextSplitter`.
   - These chunks are embedded and stored in a local ChromaDB instance.
4. **Interactive Retrieval**: 
   - When a user asks a question, the system queries the Chroma vector index using semantic similarity.
   - The top `k` relevant chunks are retrieved and passed to the LLM as context, enforcing a strict boundary to prevent hallucinations.
5. **Self-Healing & Management**:
   - The dashboard tracks the status of all generated artifacts. If a generation step fails or is missing, the UI dynamically presents "Generate" buttons to heal the study state without re-transcribing the entire lecture.

---

## 🤖 Embedding Model Detail

The system utilizes the **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** embedding model from Hugging Face.
- **Why this model?** It provides excellent semantic representation for both English and Hindi text, ensuring that the vector search correctly retrieves context regardless of the language spoken in the lecture.
- **Performance:** It is highly optimized for performance and accuracy, striking a perfect balance between speed and vector quality for real-time RAG applications.

---

## ✨ Features

- **Subject-wise Grid System**: Organize and group lectures by Subject. The Dashboard displays subjects in a beautiful grid of card icons.
- **In-Workspace Lecture Management**: Rename and delete lectures directly from the active lecture dashboard. Deleting a lecture cleanly drops SQLite records and deletes its Chroma search collection index.
- **Self-Healing Materials**: Warning banners automatically appear for lectures with missing study artifacts.
- **Robust JSON Generation**: Depth-counting bracket matching parser strips comments to avoid decoding errors.
- **Generate Study Materials**: Executive summaries, key concepts, definitions, formulas, exam notes, revision notes, and action items.
- **Generate Quizzes**: MCQs, true/false questions, short-answer questions, and answer keys.
- **Flashcard Export**: CSV and Anki tab-separated exports.
- **Ask Questions (RAG)**: Ask questions that are answered **only** from retrieved lecture chunks.
- **Clean UI**: Professional layout with Streamlit developer toolbars, deploy bars, and default footers hidden.
- **Security**: Optional password gate.

---

## 🚀 Setup & Installation

Python 3.11 is recommended.

```bash
cd lecture-ai
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env
```

**Prerequisites:** Install [FFmpeg](https://ffmpeg.org/) and ensure it is available on your system `PATH` (required for Whisper and YouTube audio extraction).

### Configure Environment

Edit your `.env` file:

```env
# Using Google Gemini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key

# Or using an OpenAI-compatible endpoint:
# LLM_PROVIDER=openai
# OPENAI_API_KEY=your_key
# OPENAI_MODEL=gpt-4o-mini
```

### Run locally

```bash
streamlit run app.py
```

---

## ☁️ Deployment

### 1. Deploying on Hugging Face Spaces

Deploying Lecture AI on Hugging Face Spaces is straightforward and highly recommended for sharing with the community.

1. **Create a Space**: Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. **Setup**:
   - Choose a Space name.
   - Select **Streamlit** as the Space SDK.
   - Choose the Space hardware (the free tier works, but consider upgrading if you use heavier Whisper models).
3. **Upload Files**: Commit and push the `lecture-ai` repository files to the Space.
4. **Configure Secrets**: Go to the Space **Settings** -> **Variables and secrets** and add your environment variables:
   - `GEMINI_API_KEY` (or `OPENAI_API_KEY`)
   - `LLM_PROVIDER` (e.g., `gemini`)
5. **Add FFmpeg support**: Create a `packages.txt` file in the root directory containing the following line to install FFmpeg via Debian:
   ```text
   ffmpeg
   ```
6. **Launch**: Your application will build and start automatically!

### 2. Deployment: Streamlit Cloud

1. Push `lecture-ai` to GitHub.
2. Create a Streamlit Cloud app and set the entry point to `app.py`.
3. Add secrets/environment variables (`GEMINI_API_KEY`, `LLM_PROVIDER`).
4. Add a `packages.txt` file with `ffmpeg` for system-level audio processing dependencies.

### 3. Deployment: Docker & Render

**Docker:**
```bash
docker build -t lecture-ai .
docker run --env-file .env -p 8501:8501 lecture-ai
```

**Render:**
1. Create a new Render Web Service and choose Docker as the runtime.
2. Set environment variables from `.env.example`.
3. Expose port `8501`.
4. Use persistent disk storage to keep SQLite data and Chroma indexes between redeploys.

---

## 📝 Production & Troubleshooting Notes

- `WHISPER_MODEL=base` is a practical local default. Use `small`, `medium`, or `large` for better quality if your machine can handle it.
- **Database**: SQLite stores lecture metadata, transcripts, and generated artifacts. ChromaDB stores vector indexes under `chroma_store/`.
- **Storage**: Uploaded files and exports are stored under `data/`. For multi-user production, replace the optional password gate with a real auth provider and move file/vector storage to managed infrastructure.
- **Troubleshooting**: 
  - *Missing FFmpeg*: Install FFmpeg and restart your terminal.
  - *Whisper too slow*: Set `WHISPER_MODEL=tiny`.
  - *Chroma errors*: Ensure `torch`, `sentence-transformers`, `langchain-chroma`, and `langchain-huggingface` installed successfully.
