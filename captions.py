"""Generate burned-in captions for a clip using word-level timestamps.

Transcription is done via ClipsAI's Transcriber, which wraps WhisperX. This
needs `whisperx` installed in addition to `clipsai` (see requirements.txt) -
it's a heavy, optional dependency, so the import happens lazily inside the
functions that need it rather than at module load time.
"""
import subprocess
from pathlib import Path
from typing import List


def _format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def transcribe_clip(video_path: str):
    """Transcribe a (short) clip and return a ClipsAI Transcription object
    (word/sentence/character-level timestamps, relative to this file)."""
    from clipsai import Transcriber  # lazy import - heavy, optional dependency

    transcriber = Transcriber()
    return transcriber.transcribe(audio_file_path=video_path)


def write_srt(transcription, out_srt_path: str, max_words_per_caption: int = 5) -> None:
    """Group a Transcription's words into short caption lines and write an .srt file."""
    words = transcription.words
    chunks: List[list] = []
    current: list = []
    for w in words:
        current.append(w)
        if len(current) >= max_words_per_caption:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)

    with open(out_srt_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, 1):
            start = chunk[0].start_time
            end = chunk[-1].end_time
            text = " ".join(w.text.strip() for w in chunk)
            f.write(f"{i}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{text}\n\n")


def burn_captions(video_path: str, srt_path: str, out_path: str) -> None:
    """Burn an .srt file into the video as hardcoded (always-on) captions."""
    srt_escaped = str(Path(srt_path).resolve()).replace("\\", "/").replace(":", "\\:")
    vf = (
        f"subtitles='{srt_escaped}':force_style="
        "'FontName=DejaVu Sans,FontSize=16,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BorderStyle=3,Outline=2,Shadow=0,"
        "Alignment=2,MarginV=80'"
    )
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "copy",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def add_captions_to_clip(video_path: str, out_path: str) -> None:
    """Transcribe `video_path` and write a captioned copy to `out_path`."""
    transcription = transcribe_clip(video_path)
    srt_path = str(Path(video_path).with_suffix(".srt"))
    write_srt(transcription, srt_path)
    burn_captions(video_path, srt_path, out_path)
