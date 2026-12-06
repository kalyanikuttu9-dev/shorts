"""Cut a segment from a source video and reframe it to vertical 9:16."""
import subprocess
from typing import Tuple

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


def clip_and_reframe(
    video_path: str,
    start: float,
    end: float,
    out_path: str,
    crop_mode: str = "center",
) -> None:
    """Cut [start, end] from video_path, reframe to 9:16 @ 1080x1920, write to out_path.

    crop_mode:
      "center" - simple centered crop (fast, always available)
      "smart"  - basic face-detection pass picks a better crop x-offset (needs opencv)
    """
    duration = end - start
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
