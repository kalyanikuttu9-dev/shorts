"""Download a video (YouTube/Twitch VOD/etc.) with yt-dlp."""
import sys
from pathlib import Path

from yt_dlp import YoutubeDL


def download_video(url: str, out_dir: str = "downloads") -> str:
    """Download the best available video+audio stream and return the local file path."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": f"{out_dir}/%(id)s.%(ext)s",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        mp4_path = str(Path(filename).with_suffix(".mp4"))
        return mp4_path if Path(mp4_path).exists() else filename


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python download.py <url> [out_dir]")
        sys.exit(1)
    url = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "downloads"
    path = download_video(url, out_dir)
    print(f"Downloaded to: {path}")
