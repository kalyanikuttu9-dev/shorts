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
import os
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
        "--skip-start", type=float, default=20.0,
        help="ignore this many seconds at the start of the video when auto-detecting "
             "highlights, to skip intro stings/disclaimer cards (auto mode)",
    )
    ap.add_argument(
        "--skip-end", type=float, default=20.0,
        help="ignore this many seconds at the end of the video when auto-detecting "
             "highlights, to skip outro stings/cards (auto mode)",
    )
    ap.add_argument(
        "--crop", choices=["center", "smart", "clipsai", "split"], default="center",
        help=(
            "'smart' uses basic face detection to recenter the vertical crop. "
            "'clipsai' uses the ClipsAI library's speaker-tracking resize "
            "(heavier deps, needs --hf-token; only helps if a facecam is "
            "actually visible in the source video). 'split' stacks a fixed "
            "facecam-box crop on top of a wide gameplay crop (needs "
            "--facecam-box; fast, no AI, assumes a fixed webcam overlay position)."
        ),
    )
    ap.add_argument(
        "--facecam-box", default=None,
        help="For --crop split: 'x0,y0,x1,y1' as fractions (0-1) of the frame "
             "where your webcam overlay sits, e.g. '0.82,0.24,1.0,0.42' for a "
             "box in the top-right corner. Measure this from one of your own "
             "source frames/screenshots.",
    )
    ap.add_argument(
        "--top-ratio", type=float, default=0.42,
        help="For --crop split: fraction of the output's height given to the "
             "facecam (top) portion; the rest goes to gameplay (bottom).",
    )
    ap.add_argument(
        "--hf-token", default=os.environ.get("PYANNOTE_TOKEN"),
        help="HuggingFace token for Pyannote, required for --crop clipsai. "
             "Falls back to the PYANNOTE_TOKEN environment variable.",
    )
    ap.add_argument(
        "--captions", action="store_true",
        help="Burn in auto-generated captions on each clip (needs whisperx; "
             "heavy and slow on CPU-only runners).",
    )
    ap.add_argument(
        "--face-margin", type=int, default=60,
        help="Pixel margin around the detected face for --crop clipsai. Larger "
             "values crop looser/less tight around the face (default 60; "
             "ClipsAI's own default is 20, which can clip the face at frame edges).",
    )
    ap.add_argument("--out-dir", default="shorts_out")
    ap.add_argument("--downloads-dir", default="downloads")
    args = ap.parse_args()

    if args.crop == "clipsai" and not args.hf_token:
        raise SystemExit(
            "--crop clipsai needs a HuggingFace token: pass --hf-token or set "
            "the PYANNOTE_TOKEN environment variable."
        )

    facecam_box = None
    if args.crop == "split":
        if not args.facecam_box:
            raise SystemExit("--crop split needs --facecam-box 'x0,y0,x1,y1'")
        try:
            facecam_box = tuple(float(v) for v in args.facecam_box.split(","))
            if len(facecam_box) != 4:
                raise ValueError
        except ValueError:
            raise SystemExit("--facecam-box must be four comma-separated numbers, e.g. '0.82,0.24,1.0,0.42'")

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
            skip_start=args.skip_start,
            skip_end=args.skip_end,
        )

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(clips, 1):
        out_path = str(Path(args.out_dir) / f"short_{i:02d}.mp4")
        print(f"[{i}/{len(clips)}] Clipping {start:.1f}s-{end:.1f}s -> {out_path}")
        clip_and_reframe(
            video_path, start, end, out_path,
            crop_mode=args.crop, pyannote_auth_token=args.hf_token,
            face_margin=args.face_margin,
            facecam_box=facecam_box, top_ratio=args.top_ratio,
        )

        if args.captions:
            from captions import add_captions_to_clip  # lazy - optional, heavy dep
            print(f"    Adding captions to {out_path}...")
            captioned_path = str(Path(args.out_dir) / f"short_{i:02d}_captioned.mp4")
            add_captions_to_clip(out_path, captioned_path)
            Path(out_path).unlink()
            Path(captioned_path).rename(out_path)

    print(f"\nDone. {len(clips)} shorts written to {args.out_dir}/")


if __name__ == "__main__":
    main()
