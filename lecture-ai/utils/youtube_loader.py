from __future__ import annotations

import logging
from pathlib import Path

from config import UPLOAD_DIR

logger = logging.getLogger(__name__)


class YouTubeLoadError(RuntimeError):
    pass


def load_youtube_transcript(url: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api.formatters import TextFormatter
        from urllib.parse import parse_qs, urlparse
    except ImportError as exc:
        raise YouTubeLoadError(
            "Install youtube-transcript-api to read YouTube captions."
        ) from exc

    parsed = urlparse(url)
    video_id = parse_qs(parsed.query).get("v", [None])[0]
    if not video_id and "youtu.be" in parsed.netloc:
        video_id = parsed.path.strip("/")
    if not video_id:
        raise YouTubeLoadError("Could not identify a YouTube video id from the URL.")

    try:
        transcript_list = YouTubeTranscriptApi().list(video_id)
        try:
            # Try to get manually created English/Hindi captions first
            transcript = transcript_list.find_manually_created_transcript(["en", "en-IN", "hi"])
        except Exception:
            # Fallback to auto-generated captions (this fixes the MIT video issue!)
            transcript = transcript_list.find_generated_transcript(["en", "en-IN", "hi"])
        
        return TextFormatter().format_transcript(transcript.fetch()).strip()
    except Exception as exc:
        raise YouTubeLoadError(f"Failed to fetch YouTube captions: {exc}") from exc


def download_youtube_audio(url: str) -> Path:
    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeLoadError("Install yt-dlp to download YouTube audio.") from exc

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(UPLOAD_DIR / "%(title).120s.%(ext)s"),
        "quiet": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}],
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)
        title = info.get("title", "youtube_lecture")
        audio_path = UPLOAD_DIR / f"{title[:120]}.mp3"
    if not audio_path.exists():
        matches = sorted(UPLOAD_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not matches:
            raise YouTubeLoadError("YouTube audio download completed, but no MP3 was found.")
        return matches[0]
    return audio_path
