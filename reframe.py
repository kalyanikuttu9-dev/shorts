"""Cut a segment from a source video and reframe it to vertical 9:16."""
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

try:
    import cv2  # type: ignore
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


def _probe_dimensions(video_path: str) -> Tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0", video_path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split("x")
    return int(w), int(h)


def _smart_crop_x(video_path: str, start: float, duration: float, src_w: int, crop_w: int) -> int:
    """Sample a few frames in the clip, average the detected-face center-x,
    and return a crop x-offset that keeps faces in frame. Falls back to a
    centered crop if opencv isn't installed or no face is found."""
    if not HAVE_CV2:
        return (src_w - crop_w) // 2

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    centers = []
    for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
        t = start + duration * frac
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])  # largest face
            centers.append(fx + fw / 2)
    cap.release()

    if not centers:
        return (src_w - crop_w) // 2

    avg_center = sum(centers) / len(centers)
    x = int(avg_center - crop_w / 2)
    return max(0, min(x, src_w - crop_w))


def _clipsai_resize(video_path: str, out_path: str, pyannote_auth_token: str,
                     aspect_ratio: Tuple[int, int] = (9, 16),
                     face_detect_margin: int = 60) -> None:
    """Reframe `video_path` using ClipsAI's speaker-tracking resize algorithm
    (Pyannote diarization + scene detection + MTCNN/MediaPipe face detection)
    instead of a single static crop window.

    Needs the optional `clipsai` + `whisperx` packages installed, ffmpeg,
    libmagic, and a HuggingFace token that has accepted the
    pyannote/speaker-diarization-3.0 and pyannote/segmentation-3.0 model terms.
    This is heavy (pulls in torch, pyannote, face-detection models) and
    noticeably slower than --crop center/smart, especially on a CPU-only
    runner - budget real time for it.

    Important limitation: this only helps if the source video actually
    contains a visible face to track (a webcam/facecam baked into the frame,
    like a podcast or talking-head recording). If the footage is pure
    gameplay/screen capture with no facecam in frame at all, there is nothing
    for it to find, and it will fall back to something close to a static crop
    - no reframing tool can recover a facecam that was never recorded.
    """
    import clipsai  # lazy import - heavy, optional dependency

    crops = clipsai.resize(
        video_file_path=video_path,
        pyannote_auth_token=pyannote_auth_token,
        aspect_ratio=aspect_ratio,
        face_detect_margin=face_detect_margin,
        face_detect_post_process=True,  # smooths the crop motion, less edge-clipping jitter
    )
    media_editor = clipsai.MediaEditor()
    media_file = clipsai.AudioVideoFile(video_path)
    media_editor.resize_video(
        original_video_file=media_file,
        resized_video_file_path=out_path,
        width=crops.crop_width,
        height=crops.crop_height,
        segments=crops.to_dict()["segments"],
    )


def _split_crop(
    video_path: str,
    start: float,
    duration: float,
    out_path: str,
    facecam_box: Tuple[float, float, float, float],
    top_ratio: float = 0.42,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
) -> None:
    """Build a stacked layout: the webcam-overlay region (top) + a wide crop
    of the full gameplay frame (bottom), matching the common "facecam on top,
    gameplay below" shorts layout. This is a fixed, deterministic crop (no
    face tracking) - it assumes the webcam box sits in the same relative
    position in every frame, which holds for a fixed OBS/streaming overlay.

    facecam_box: (x0, y0, x1, y1) as FRACTIONS of the full source frame
    (0.0-1.0), e.g. (0.82, 0.24, 1.0, 0.42) for a box in the top-right corner
    occupying the rightmost 18% of width and a band from 24%-42% of height.
    """
    src_w, src_h = _probe_dimensions(video_path)
    fx0, fy0, fx1, fy1 = facecam_box
    fcx = int(round(fx0 * src_w))
    fcy = int(round(fy0 * src_h))
    fcw = int(round((fx1 - fx0) * src_w))
    fch = int(round((fy1 - fy0) * src_h))

    top_h = int(round(canvas_h * top_ratio))
    bottom_h = canvas_h - top_h

    # Gameplay (bottom): center-crop the full frame to the target aspect, then scale.
    bottom_crop_w = min(src_w, int(round(src_h * canvas_w / bottom_h)))
    bottom_x = (src_w - bottom_crop_w) // 2

    filter_complex = (
        f"[0:v]crop={fcw}:{fch}:{fcx}:{fcy},"
        f"scale={canvas_w}:{top_h}:force_original_aspect_ratio=increase,"
        f"crop={canvas_w}:{top_h}[top];"
        f"[0:v]crop={bottom_crop_w}:{src_h}:{bottom_x}:0,"
        f"scale={canvas_w}:{bottom_h}[bottom];"
        f"[top][bottom]vstack=inputs=2,format=yuv420p[outv]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start), "-t", str(duration),
        "-i", video_path,
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def clip_and_reframe(
    video_path: str,
    start: float,
    end: float,
    out_path: str,
    crop_mode: str = "center",
    pyannote_auth_token: Optional[str] = None,
    face_margin: int = 60,
    facecam_box: Optional[Tuple[float, float, float, float]] = None,
    top_ratio: float = 0.42,
) -> None:
    """Cut [start, end] from video_path, reframe to vertical, write to out_path.

    crop_mode:
      "center"  - simple centered crop (fast, always available)
      "smart"   - basic face-detection pass picks a better crop x-offset (needs opencv)
      "clipsai" - ClipsAI's speaker-tracking resize (needs clipsai + whisperx +
                  a pyannote_auth_token; see _clipsai_resize's docstring)
      "split"   - fixed facecam-on-top + gameplay-below layout (needs facecam_box;
                  see _split_crop's docstring). No AI/tracking - fast and reliable
                  as long as your webcam overlay stays in the same spot.
    """
    duration = end - start

    if crop_mode == "split":
        if not facecam_box:
            raise ValueError(
                "crop_mode='split' requires facecam_box=(x0,y0,x1,y1) as "
                "fractions of the frame - see _split_crop's docstring."
            )
        _split_crop(video_path, start, duration, out_path, facecam_box, top_ratio=top_ratio)
        return

    if crop_mode == "clipsai":
        if not pyannote_auth_token:
            raise ValueError(
                "crop_mode='clipsai' requires pyannote_auth_token "
                "(a HuggingFace token that has accepted the pyannote model terms)."
            )
        # ClipsAI works on a whole file, so cut the segment to its own temp
        # file first (re-encoded for an accurate seek), then resize that.
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_cut = tmp.name
        try:
            cut_cmd = [
                "ffmpeg", "-y",
                "-ss", str(start), "-t", str(duration),
                "-i", video_path,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                tmp_cut,
            ]
            subprocess.run(cut_cmd, check=True)
            _clipsai_resize(tmp_cut, out_path, pyannote_auth_token, face_detect_margin=face_margin)
        finally:
            Path(tmp_cut).unlink(missing_ok=True)
        return

    src_w, src_h = _probe_dimensions(video_path)
    crop_w = min(int(src_h * 9 / 16), src_w)

    if crop_mode == "smart":
        x_offset = _smart_crop_x(video_path, start, duration, src_w, crop_w)
    else:
        x_offset = (src_w - crop_w) // 2

    vf = f"crop={crop_w}:{src_h}:{x_offset}:0,scale=1080:1920"

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start), "-t", str(duration),
        "-i", video_path,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        out_path,
    ]
    subprocess.run(cmd, check=True)
