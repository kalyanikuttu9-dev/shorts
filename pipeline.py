"""End-to-end CLI: download a stream, find highlights (or use manual timestamps),
then cut + reframe each one into a vertical short.

Examples:
    # Fully automatic - find 6 loud moments, 45s clips, basic face-aware crop
    python pipeline.py --url "https://youtube.com/watch?v=XXXX" \\
        --mode auto --count 6 --clip-length 45 --crop smart

    # Manual timestamps (JSON file: [{"start": "1:23", "end": "2:10"}, ...])
    python pipeline.py --url "https://youtube.com/watch?v=XXXX" \\
        --mode manual --timestamps timestamps.json --crop center
"""
import argparse
import json
from pathlib import Path

from download import download_video
from highlights import detect_highlights
from reframe import clip_and_reframe


def parse_timestamp(ts: str) -> float:
    """Accept 'SS', 'MM:SS' or 'HH:MM:SS' and return seconds."""
    parts = [float(p) for p in str(ts).split(":")]
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def load_manual_timestamps(path: str):
    data = json.loads(Path(path).read_text())
    return [(parse_timestamp(d["start"]), parse_timestamp(d["end"])) for d in data]


def main():
    ap = argparse.ArgumentParser(description="Turn a long stream into vertical shorts.")
    ap.add_argument("--url", required=True, help="YouTube/Twitch VOD URL")
    ap.add_argument("--mode", choices=["auto", "manual"], default="auto")
    ap.add_argument("--timestamps", help="JSON file with manual [{start,end}] (mode=manual)")
    ap.add_argument("--clip-length", type=float, default=45.0, help="seconds per clip (auto mode)")
    ap.add_argument("--count", type=int, default=6, help="number of clips to produce (auto mode)")
    ap.add_argument("--min-gap", type=float, default=60.0, help="min seconds between picked peaks (auto mode)")
    ap.add_argument(
        "--crop", choices=["center", "smart"], default="center",
        help="'smart' uses basic face detection to recenter the vertical crop",
    )
    ap.add_argument("--out-dir", default="shorts_out")
    ap.add_argument("--downloads-dir", default="downloads")
    args = ap.parse_args()

    print(f"Downloading: {args.url}")
    video_path = download_video(args.url, args.downloads_dir)
    print(f"Downloaded to {video_path}")

    if args.mode == "manual":
        if not args.timestamps:
            raise SystemExit("--timestamps is required when --mode manual")
        clips = load_manual_timestamps(args.timestamps)
    else:
        print("Scanning audio for highlight moments...")
        clips = detect_highlights(
            video_path,
            clip_length=args.clip_length,
            count=args.count,
            min_gap=args.min_gap,
        )

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(clips, 1):
        out_path = str(Path(args.out_dir) / f"short_{i:02d}.mp4")
        print(f"[{i}/{len(clips)}] Clipping {start:.1f}s-{end:.1f}s -> {out_path}")
        clip_and_reframe(video_path, start, end, out_path, crop_mode=args.crop)

    print(f"\nDone. {len(clips)} shorts written to {args.out_dir}/")


if __name__ == "__main__":
    main()
