"""Detect likely-interesting moments in a long video using audio energy (RMS) spikes.

Approach:
1. Run ffmpeg with astats+ametadata to dump per-frame RMS loudness to a log file.
2. Parse the log into (time, rms_db) pairs.
3. Bucket into fixed-size windows, average the dB level in each.
4. Pick the loudest windows, spaced at least `min_gap` seconds apart, and expand
   each into a clip of `clip_length` seconds.

This is a simple, dependency-light proxy for "exciting moment": laughter, yelling,
big reactions, music stings, crowd noise etc. all show up as loudness spikes. It
won't understand content the way a transcript-based tool would, but it needs only
ffmpeg and gets you a solid first pass of candidate clips.
"""
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple


def _extract_rms_track(video_path: str, window: float = 1.0) -> List[Tuple[float, float]]:
    """Return a list of (time_seconds, avg_rms_db) sampled roughly every `window` seconds."""
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as tmp:
        log_path = tmp.name

    filter_chain = (
        "astats=metadata=1:reset=1,"
        f"ametadata=print:key=lavfi.astats.Overall.RMS_level:file={log_path}"
    )
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-af", filter_chain,
        "-f", "null", "-",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    text = Path(log_path).read_text(errors="ignore")
    Path(log_path).unlink(missing_ok=True)

    # ametadata print lines look like:
    #   frame:123 pts:123456 pts_time:12.34
    #   lavfi.astats.Overall.RMS_level=-23.456
    times, levels = [], []
    pending_time = None
    for line in text.splitlines():
        t_match = re.search(r"pts_time:([\d.]+)", line)
        if t_match:
            pending_time = float(t_match.group(1))
            continue
        l_match = re.search(r"RMS_level=(-?[\d.]+|-inf)", line)
        if l_match and pending_time is not None:
            raw = l_match.group(1)
            level = -120.0 if raw == "-inf" else float(raw)
            times.append(pending_time)
            levels.append(level)
            pending_time = None

    if not times:
        return []

    buckets = {}
    for t, lvl in zip(times, levels):
        key = int(t // window)
        buckets.setdefault(key, []).append(lvl)
    track = [(k * window, sum(v) / len(v)) for k, v in sorted(buckets.items())]
    return track


def detect_highlights(
    video_path: str,
    clip_length: float = 45.0,
    count: int = 6,
    min_gap: float = 60.0,
) -> List[Tuple[float, float]]:
    """Return up to `count` (start, end) tuples for the loudest, most spread-out moments."""
    track = _extract_rms_track(video_path, window=1.0)
    if not track:
        raise RuntimeError("Could not extract audio energy — does the file have an audio track?")

    track_by_loudness = sorted(track, key=lambda x: x[1], reverse=True)

    chosen: List[float] = []
    for t, _level in track_by_loudness:
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
        if len(chosen) >= count:
            break

    chosen.sort()
    clips = []
    for peak_time in chosen:
        # Start a bit before the peak so the clip has context leading into it.
        start = max(0.0, peak_time - clip_length * 0.3)
        end = start + clip_length
        clips.append((start, end))
    return clips
