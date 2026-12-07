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


def clip_and_reframe(
    video_path: str,
    start: float,
    end: float,
    out_path: str,
    crop_mode: str = "center",
    pyannote_auth_token: Optional[str] = None,
    face_margin: int = 60,
) -> None:
    """Cut [start, end] from video_path, reframe to vertical, write to out_path.

    crop_mode:
      "center"  - simple centered crop (fast, always available)
      "smart"   - basic face-detection pass picks a better crop x-offset (needs opencv)
      "clipsai" - ClipsAI's speaker-tracking resize (needs clipsai + whisperx +
                  a pyannote_auth_token; see _clipsai_resize's docstring)
    """
    duration = end - start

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
