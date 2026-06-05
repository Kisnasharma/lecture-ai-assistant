from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from config import ensure_directories, settings
from database.repository import Lecture, LectureRepository
from exports.exporter import export_flashcards_anki, export_flashcards_csv, export_pdf
from rag.vector_store import LectureRAG, RAGError
from transcription.whisper_service import TranscriptionError, WhisperTranscriber
from utils.file_io import safe_filename, save_transcript, save_uploaded_file
from utils.generation import StudyArtifactGenerator
from utils.llm import LLMClient, LLMError
from utils.logging_config import configure_logging
from utils.youtube_loader import YouTubeLoadError, download_youtube_audio, load_youtube_transcript


ensure_directories()
configure_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Lecture AI Voice-to-Notes",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Hide Streamlit Deploy button, developer menu, and actions to keep header clean */
        [data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        #MainMenu {
            visibility: hidden !important;
        }
        footer {
            visibility: hidden !important;
            height: 0px !important;
            overflow: hidden !important;
        }
        /* Adjust layout spacing to compensate for hidden header */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
        }
        /* Beautiful UI improvements for tabs and borders */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 16px;
            border-radius: 6px 6px 0px 0px;
            background-color: transparent;
            transition: background-color 0.2s ease;
        }
        
        /* Subject Card Button and Popover Styling */
        div[data-testid="column"] {
            position: relative !important;
        }
        
        div[data-testid="column"]:has(div[class*="st-key-btn_sub_"]) > div.element-container:nth-child(1) {
            position: absolute !important;
            top: 10px !important;
            right: 15px !important;
            z-index: 99 !important;
        }
        
        div[data-testid="column"]:has(div[class*="st-key-btn_sub_"]) > div.element-container:nth-child(1) button {
            background: transparent !important;
            border: none !important;
            color: var(--text-color) !important;
            opacity: 0.5 !important;
            font-size: 1.5rem !important;
            padding: 0 !important;
            width: 32px !important;
            height: 32px !important;
            min-height: 32px !important;
            border-radius: 50% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-shadow: none !important;
            transition: opacity 0.2s, background-color 0.2s !important;
        }
        
        div[data-testid="column"]:has(div[class*="st-key-btn_sub_"]) > div.element-container:nth-child(1) button:hover {
            background: rgba(255, 255, 255, 0.1) !important;
            opacity: 1.0 !important;
        }
        
        div[class*="st-key-btn_sub_"] button {
            background: linear-gradient(135deg, var(--secondary-background-color) 0%, rgba(255,255,255,0.01) 100%) !important;
            border: 1px solid rgba(128,128,128,0.15) !important;
            border-radius: 12px !important;
            padding: 2rem 1rem !important;
            text-align: center !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.05) !important;
            height: 200px !important;
            width: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            transition: all 0.2s ease-in-out !important;
        }
        
        div[class*="st-key-btn_sub_"] button:hover {
            border-color: #4f8cff !important;
            box-shadow: 0 6px 20px rgba(79, 140, 255, 0.15) !important;
            transform: translateY(-3px) !important;
        }
        
        div[class*="st-key-btn_sub_"] button p {
            font-size: 0.9rem !important;
            opacity: 0.8 !important;
            white-space: pre-line !important;
            line-height: 1.5 !important;
        }
        
        div[class*="st-key-btn_sub_"] button p em {
            display: none !important;
        }
        
        div[class*="st-key-btn_sub_"] button p strong {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            color: var(--text-color) !important;
            opacity: 1.0 !important;
            display: block !important;
            margin-top: 0.5rem !important;
            margin-bottom: 0.25rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, var(--secondary-background-color) 0%, rgba(255,255,255,0.02) 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            margin-bottom: 2rem;
            border: 1px solid rgba(128,128,128,0.15);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        ">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 0.5rem;">
                <span style="font-size: 2.25rem; line-height: 1;">🎓</span>
                <h1 style="
                    color: var(--text-color);
                    margin: 0;
                    font-family: var(--font), sans-serif;
                    font-size: 2.25rem;
                    font-weight: 700;
                    letter-spacing: -0.025em;
                ">Lecture Voice-to-Notes Generator</h1>
            </div>
            <p style="
                color: var(--text-color);
                opacity: 0.75;
                margin: 0;
                font-family: var(--font), sans-serif;
                font-size: 0.95rem;
                line-height: 1.5;
            ">Transcribe lectures, generate study material, and ask grounded questions from class content.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def require_auth() -> bool:
    if not settings.auth_enabled:
        return True
    if st.session_state.get("authenticated"):
        return True
    
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 2rem; margin-top: 2rem;">
            <span style="font-size: 3rem;">🎓</span>
            <h1 style="margin-top: 0.5rem; font-weight: 700; font-family: var(--font), sans-serif;">Lecture AI</h1>
            <p style="opacity: 0.7; font-family: var(--font), sans-serif;">Sign in to access your lecture workspace</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    password = st.text_input("Password", type="password")
    if st.button("Sign in", type="primary"):
        if settings.app_password and password == settings.app_password:
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Invalid password.")
    return False


@st.cache_resource
def get_repository() -> LectureRepository:
    return LectureRepository()


@st.cache_resource
def transcriber() -> WhisperTranscriber:
    return WhisperTranscriber()


@st.cache_resource
def generator() -> StudyArtifactGenerator:
    return StudyArtifactGenerator(LLMClient())


def handle_delete_lecture(repo: LectureRepository, lecture_id: int) -> None:
    try:
        LectureRAG(lecture_id).delete_index()
    except Exception as e:
        logger.warning(f"Failed to delete RAG index: {e}")
    repo.delete_lecture(lecture_id)
    if "selected_lecture_id" in st.session_state:
        del st.session_state["selected_lecture_id"]
    st.session_state["lecture_deleted"] = True


def handle_rename_subject(repo: LectureRepository, old_name: str) -> None:
    key = f"txt_rename_{old_name}"
    new_name = st.session_state.get(key, "").strip()
    if new_name and new_name != old_name:
        repo.rename_subject(old_name, new_name)
        if st.session_state.get("selected_subject") == old_name:
            st.session_state["selected_subject"] = new_name
        st.session_state["subject_renamed"] = True


def main() -> None:
    inject_custom_css()
    if not require_auth():
        return

    repo = get_repository()
    render_sidebar(repo)
    render_header()

    upload_tab, dashboard_tab, compare_tab = st.tabs(["New Lecture", "Dashboard", "Compare & Search"])
    with upload_tab:
        render_ingestion(repo)
    with dashboard_tab:
        render_dashboard(repo)
    with compare_tab:
        render_compare_and_search(repo)


def render_sidebar(repo: LectureRepository) -> None:
    with st.sidebar:
        st.header("Settings")
        st.write(f"LLM provider: `{settings.llm_provider}`")
        st.write(f"Whisper model: `{settings.whisper_model}`")
        st.write(f"Embeddings: `{settings.embedding_model}`")
        st.toggle("Dark mode hint", value=True, help="Use Streamlit's app menu to choose the dark theme.")
        
        lectures = repo.list_lectures()
        st.metric("Lectures", len(lectures))
        complete = sum(1 for key in st.session_state if key.startswith("studied_"))
        st.metric("Study progress", complete)


def render_ingestion(repo: LectureRepository) -> None:
    st.subheader("Add a lecture")
    source_mode = st.radio("Input type", ["Upload audio/video", "Upload text transcript", "YouTube URL"], horizontal=True)
    language = st.selectbox("Lecture language", ["auto", "en", "hi"], format_func=language_label)
    title = st.text_input("Lecture title", placeholder="Machine Learning Week 3")
    subject = st.text_input("Subject", placeholder="e.g. Deep Learning, Math")

    uploaded_file = None
    youtube_url = ""
    if source_mode == "Upload audio/video":
        uploaded_file = st.file_uploader("Upload MP3, WAV, or MP4", type=["mp3", "wav", "mp4", "m4a"])
    elif source_mode == "Upload text transcript":
        uploaded_file = st.file_uploader("Upload text transcript (.txt)", type=["txt"])
    else:
        youtube_url = st.text_input("YouTube lecture URL", placeholder="https://www.youtube.com/watch?v=...")

    process = st.button("Process lecture", type="primary")

    if not process:
        return
    if source_mode in ["Upload audio/video", "Upload text transcript"] and uploaded_file is None:
        st.warning("Upload a lecture file first.")
        return
    if source_mode == "YouTube URL" and not youtube_url.strip():
        st.warning("Paste a YouTube URL first.")
        return

    title = title.strip() or (uploaded_file.name if uploaded_file else "YouTube lecture")
    progress = st.progress(0, text="Preparing lecture...")
    try:
        transcript, source = ingest_transcript(
            source_mode=source_mode,
            uploaded_file=uploaded_file,
            youtube_url=youtube_url,
            language=None if language == "auto" else language,
            progress=progress,
        )
        progress.progress(45, text="Saving transcript...")
        save_transcript(title, transcript)
        subject_name = subject.strip() or "General"
        lecture_id = repo.create_lecture(title, source_mode, source, transcript, subject=subject_name)

        progress.progress(55, text="Creating notes, quiz, flashcards, and mind map...")
        artifacts = generate_artifacts(transcript)
        repo.update_artifacts(lecture_id, **artifacts)

        progress.progress(82, text="Indexing lecture for RAG...")
        LectureRAG(lecture_id).index_transcript(transcript)

        progress.progress(100, text="Done.")
        st.success("Lecture processed successfully.")
        st.session_state["selected_lecture_id"] = lecture_id
        st.session_state["selected_subject"] = subject_name
    except (TranscriptionError, YouTubeLoadError, LLMError, RAGError, RuntimeError) as exc:
        logger.exception("Lecture processing failed")
        st.error(str(exc))


def ingest_transcript(source_mode: str, uploaded_file, youtube_url: str, language: str | None, progress) -> tuple[str, str]:
    if source_mode == "Upload text transcript":
        progress.progress(15, text="Reading text transcript...")
        transcript_text = uploaded_file.getvalue().decode("utf-8")
        return transcript_text, "Text Upload"
        
    if source_mode == "Upload audio/video":
        progress.progress(15, text="Saving upload...")
        media_path = save_uploaded_file(uploaded_file)
        progress.progress(25, text="Transcribing with Whisper...")
        return transcriber().transcribe(media_path, language=language), str(media_path)

    from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
    parsed = urlparse(youtube_url)
    
    # Block raw playlist links that have no video ID
    if parsed.path == "/playlist" or (parsed.path == "/watch" and not parse_qs(parsed.query).get("v")):
        raise ValueError("Error: You pasted a channel playlist. Please paste a link to a single YouTube video.")
        
    # Automatically strip &list=... from valid video links so yt-dlp doesn't download the whole playlist
    query = parse_qs(parsed.query)
    if "list" in query:
        del query["list"]
        parsed = parsed._replace(query=urlencode(query, doseq=True))
        youtube_url = urlunparse(parsed)

    progress.progress(15, text="Checking YouTube captions...")
    try:
        transcript = load_youtube_transcript(youtube_url)
        if transcript:
            return transcript, youtube_url
    except YouTubeLoadError:
        logger.info("YouTube captions unavailable; falling back to audio download.")
    progress.progress(25, text="Downloading YouTube audio...")
    audio_path = download_youtube_audio(youtube_url)
    progress.progress(35, text="Transcribing YouTube audio...")
    return transcriber().transcribe(audio_path, language=language), youtube_url


def generate_artifacts(transcript: str) -> dict[str, Any]:
    maker = generator()
    return {
        "notes": maker.generate_notes(transcript),
        "quiz": maker.generate_quiz(transcript),
        "flashcards": maker.generate_flashcards(transcript),
        "mind_map": maker.generate_mind_map(transcript),
    }


def render_dashboard(repo: LectureRepository) -> None:
    if st.session_state.get("lecture_deleted"):
        st.success("Lecture deleted successfully!")
        del st.session_state["lecture_deleted"]
    if st.session_state.get("subject_renamed"):
        st.success("Subject renamed successfully!")
        del st.session_state["subject_renamed"]

    lectures = repo.list_lectures()
    if not lectures:
        st.info("Process a lecture to populate the dashboard.")
        return

    # 1. Subject selection screen (no subject selected)
    selected_subject = st.session_state.get("selected_subject")
    if not selected_subject:
        st.subheader("Subjects")
        
        # Group lectures by subject
        subject_counts = {}
        for l in lectures:
            sub = getattr(l, "subject", "General") or "General"
            subject_counts[sub] = subject_counts.get(sub, 0) + 1
            
        subjects = sorted(list(subject_counts.keys()))
        
        # Render a grid of subject square cards (3 columns)
        cols = st.columns(3)
        for i, sub in enumerate(subjects):
            col = cols[i % 3]
            count = subject_counts[sub]
            with col:
                # Floating three-dot menu to rename the subject MUST be rendered first
                # so that it is nth-child(1) in the column for the CSS positioning hack.
                with st.popover("⋮", help="Rename Subject"):
                    st.write(f"Rename Subject: **{sub}**")
                    new_sub_name = st.text_input("New subject name", value=sub, key=f"txt_rename_{sub}")
                    st.button(
                        "Rename",
                        key=f"btn_confirm_rename_{sub}",
                        use_container_width=True,
                        on_click=handle_rename_subject,
                        args=(repo, sub),
                    )

                # Clickable square card button
                card_label = f"**{sub}**\n\n{count} Lecture{'s' if count > 1 else ''}"
                if st.button(card_label, key=f"btn_sub_{sub}", use_container_width=True):
                    st.session_state["selected_subject"] = sub
                    st.rerun()
        return

    # 2. Lecture selection screen (subject selected, but no lecture selected)
    selected_lecture_id = st.session_state.get("selected_lecture_id")

    # Check if the selected lecture actually belongs to this subject
    if selected_lecture_id:
        active_lecture = repo.get_lecture(selected_lecture_id)
        if not active_lecture or (getattr(active_lecture, "subject", "General") or "General") != selected_subject:
            selected_lecture_id = None
            if "selected_lecture_id" in st.session_state:
                del st.session_state["selected_lecture_id"]

    if not selected_lecture_id:
        col_back, col_title = st.columns([1, 4])
        with col_back:
            if st.button("⬅️ Back to Subjects", use_container_width=True):
                del st.session_state["selected_subject"]
                st.rerun()
        with col_title:
            st.subheader(f"Subject: {selected_subject}")
            
        lectures_in_sub = [l for l in lectures if (getattr(l, "subject", "General") or "General") == selected_subject]
        
        if not lectures_in_sub:
            st.info("No lectures in this subject.")
            return

        # Render a grid of lecture cards (2 columns)
        st.write("")
        cols = st.columns(2)
        for i, l in enumerate(lectures_in_sub):
            col = cols[i % 2]
            with col:
                st.markdown(
                    f"""
                    <div style="
                        background: var(--secondary-background-color);
                        border: 1px solid rgba(128,128,128,0.12);
                        border-radius: 8px;
                        padding: 1.25rem;
                        margin-bottom: 0.5rem;
                        box-shadow: 0 2px 8px rgba(0,0,0,0.02);
                    ">
                        <h4 style="margin: 0 0 0.5rem 0; color: var(--text-color); font-weight: 600; font-size: 1.1rem;">{l.title}</h4>
                        <p style="margin: 0; opacity: 0.6; font-size: 0.8rem;">Uploaded: {l.created_at[:10]} {l.created_at[11:16]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                if st.button("Study Lecture", key=f"open_lec_{l.id}", use_container_width=True):
                    st.session_state["selected_lecture_id"] = l.id
                    st.rerun()
        return

    # 3. Active lecture workspace (subject and lecture selected)
    lecture = repo.get_lecture(selected_lecture_id)
    if not lecture:
        st.error("Selected lecture was not found.")
        return

    # Navigation bar in workspace
    col_back, col_title = st.columns([1, 4])
    with col_back:
        if st.button("⬅️ Back to Lectures", use_container_width=True):
            del st.session_state["selected_lecture_id"]
            st.rerun()
    with col_title:
        st.subheader(f"{selected_subject} / {lecture.title}")

    # Offer to generate study material if it is missing
    missing_artifacts = not (lecture.notes and lecture.quiz and lecture.flashcards and lecture.mind_map)
    if missing_artifacts:
        col_msg, col_btn = st.columns([3, 1])
        with col_msg:
            st.warning("Study material (notes, quiz, flashcards, or mind map) has not been generated for this lecture yet.")
        with col_btn:
            if st.button("Generate Material", type="primary", key=f"gen_{lecture.id}", use_container_width=True):
                with st.spinner("Generating study material..."):
                    try:
                        artifacts = generate_artifacts(lecture.transcript)
                        repo.update_artifacts(lecture.id, **artifacts)
                        st.success("Study material generated successfully!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to generate: {exc}")

    # Action bar for managing the active lecture
    with st.expander("🛠️ Rename or Delete Lecture", expanded=False):
        col_ren, col_del = st.columns(2)
        with col_ren:
            new_title = st.text_input("Rename lecture", value=lecture.title, key=f"rename_{lecture.id}")
            if new_title.strip() and new_title.strip() != lecture.title:
                if st.button("Save Name", use_container_width=True, key=f"save_name_{lecture.id}"):
                    repo.rename_lecture(lecture.id, new_title.strip())
                    st.success("Lecture renamed!")
                    st.rerun()
        with col_del:
            st.write("Danger Zone")
            with st.popover("🗑️ Delete Lecture", use_container_width=True):
                st.warning(f"Are you sure you want to delete '{lecture.title}'?")
                st.write("This will permanently delete the transcript, notes, quiz, flashcards, mind map, and RAG database index.")
                st.button(
                    "Confirm Delete",
                    type="primary",
                    use_container_width=True,
                    key=f"delete_btn_{lecture.id}",
                    on_click=handle_delete_lecture,
                    args=(repo, lecture.id),
                )

    studied = st.checkbox(
        "Marked as revised",
        key=f"studied_{lecture.id}",
        help="Tracks lightweight study progress in this browser session.",
    )
    if studied:
        st.success("Revision marked complete.")

    tabs = st.tabs(["Transcript", "Notes", "Quiz", "Flashcards", "Chat Assistant", "Mind Map", "Exports"])
    with tabs[0]:
        st.download_button("Download transcript", lecture.transcript, file_name=f"{safe_filename(lecture.title)}.txt")
        st.text_area("Transcript", lecture.transcript, height=520)
    with tabs[1]:
        render_notes(lecture.notes)
    with tabs[2]:
        render_quiz(lecture.quiz)
    with tabs[3]:
        render_flashcards(lecture.flashcards)
    with tabs[4]:
        render_chat(lecture)
    with tabs[5]:
        render_mind_map(lecture.mind_map)
    with tabs[6]:
        render_exports(lecture)


def render_notes(notes: dict[str, Any]) -> None:
    if not notes:
        st.warning("Notes have not been generated yet.")
        return
    for section, content in notes.items():
        with st.expander(section.replace("_", " ").title(), expanded=section == "executive_summary"):
            render_value(content)


def render_quiz(quiz: dict[str, Any]) -> None:
    if not quiz:
        st.warning("Quiz has not been generated yet.")
        return
    for section, questions in quiz.items():
        st.markdown(f"### {section.replace('_', ' ').title()}")
        render_value(questions)


def render_flashcards(flashcards: list[dict[str, str]]) -> None:
    if not flashcards:
        st.warning("Flashcards have not been generated yet.")
        return
    for index, card in enumerate(flashcards, start=1):
        with st.expander(f"{index}. {card.get('question', 'Flashcard')}"):
            st.write(card.get("answer", ""))


def render_chat(lecture: Lecture) -> None:
    st.write("Ask questions that can be answered from this lecture only.")
    voice = getattr(st, "audio_input", None)
    if voice:
        voice("Optional voice question")
    question = st.chat_input("What did the professor say about...")
    if not question:
        return
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            result = LectureRAG(lecture.id).answer(question)
            st.write(result["answer"])
            with st.expander("Retrieved lecture chunks"):
                for source in result["sources"]:
                    st.caption(f"Chunk {source['chunk']}")
                    st.write(source["content"])
        except (RAGError, LLMError) as exc:
            st.error(str(exc))


def render_mind_map(mind_map: dict[str, Any]) -> None:
    if not mind_map:
        st.warning("Mind map has not been generated yet.")
        return
    st.markdown(render_tree(mind_map))


def render_exports(lecture: Lecture) -> None:
    notes_path = export_pdf(lecture.title, lecture.notes, f"{safe_filename(lecture.title)}_notes.pdf")
    quiz_path = export_pdf(f"{lecture.title} Quiz", lecture.quiz, f"{safe_filename(lecture.title)}_quiz.pdf")
    flashcards_path = export_pdf(
        f"{lecture.title} Flashcards",
        {"flashcards": lecture.flashcards},
        f"{safe_filename(lecture.title)}_flashcards.pdf",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            label="Build notes PDF",
            data=notes_path.read_bytes(),
            file_name=notes_path.name,
            mime="application/pdf",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="Build quiz PDF",
            data=quiz_path.read_bytes(),
            file_name=quiz_path.name,
            mime="application/pdf",
            use_container_width=True,
        )
    with col3:
        st.download_button(
            label="Build flashcard PDF",
            data=flashcards_path.read_bytes(),
            file_name=flashcards_path.name,
            mime="application/pdf",
            use_container_width=True,
        )


def render_compare_and_search(repo: LectureRepository) -> None:
    lectures = repo.list_lectures()
    if not lectures:
        st.info("Add lectures before using comparison and search.")
        return

    st.subheader("Topic-wise search")
    query = st.text_input("Search transcripts", placeholder="neural networks, gradient descent...")
    if query:
        for lecture in lectures:
            hits = [line for line in lecture.transcript.splitlines() if query.lower() in line.lower()]
            if hits:
                with st.expander(lecture.title):
                    for hit in hits[:10]:
                        st.write(hit)

    st.subheader("Lecture comparison")
    selected = st.multiselect(
        "Choose two or more lectures",
        lectures,
        format_func=lambda lecture: lecture.title,
        max_selections=4,
    )
    if st.button("Compare selected lectures", disabled=len(selected) < 2):
        prompt = "\n\n".join(
            f"Lecture: {lecture.title}\nTranscript excerpt:\n{lecture.transcript[:5000]}" for lecture in selected
        )
        try:
            comparison = LLMClient().generate_text(
                f"Compare these lectures for overlap, unique concepts, contradictions, and study priorities:\n{prompt}",
                temperature=0.2,
            )
            st.write(comparison)
        except LLMError as exc:
            st.error(str(exc))

    st.subheader("Multi-document RAG")
    multi_question = st.text_input("Ask across selected lectures")
    if multi_question and selected:
        contexts = "\n\n".join(
            f"[{lecture.title}]\n{LectureRAG(lecture.id).answer(multi_question, k=3)['answer']}"
            for lecture in selected
        )
        try:
            st.write(
                LLMClient().generate_text(
                    f"Answer by synthesizing only these per-lecture answers:\n{contexts}\n\nQuestion: {multi_question}",
                    temperature=0.1,
                )
            )
        except (RAGError, LLMError) as exc:
            st.error(str(exc))


def render_value(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            render_value(item)
        return
    if isinstance(value, dict):
        st.json(value, expanded=False)
        return
    st.write(value)


def render_tree(node: dict[str, Any], depth: int = 0) -> str:
    topic = node.get("topic", "Topic")
    line = f"{'  ' * depth}- {topic}\n"
    return line + "".join(render_tree(child, depth + 1) for child in node.get("children", []))


def download_file(path: Path, label: str) -> None:
    st.download_button(label, path.read_bytes(), file_name=path.name)


def language_label(code: str) -> str:
    return {"auto": "Auto detect", "en": "English", "hi": "Hindi"}.get(code, code)


if __name__ == "__main__":
    main()
