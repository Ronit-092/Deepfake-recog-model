# PIPELINE CHOICE: extract_frames() (seek-based) is used for the real pipeline.
# Measured agreement with extract_frames_sequential() (10 evenly spaced frames per video):
#   FF++ c23 originals: 5 videos, 50/50 frames identical
#   Celeb-DF v2 (5 each from Celeb-real, Celeb-synthesis, YouTube-real):
#     15 videos, 150/150 frames identical
# Only the first 5 files per folder (sorted) were tested; FF++ fakes are untested.
# Sequential extraction is kept as a checking tool.

import cv2
from pathlib import Path
import numpy as np


def compute_frame_indices(total_frames, num_frames):
    """
    Compute evenly spaced frame indices.

    Args:
        total_frames (int): Number of frames the video reports.
        num_frames (int): Number of frames requested.

    Returns:
        list: Evenly spaced int frame indices, or an empty list if the input is invalid.
    """
    if total_frames <= 0:
        print("Error: Video has no readable frames.")
        return []
    if num_frames <= 0:
        print("Error: num_frames must be greater than zero.")
        return []

    num_frames = min(num_frames, total_frames)
    return np.linspace(0, total_frames - 1, num=num_frames, dtype=int).tolist()


def inspect_video(video_path):
    """
    Inspect a video file, print its basic properties and return them.

    Args:
        video_path (str or Path): Path to the video file.

    Returns:
        dict or None: Keys fps, frame_count, width, height, duration;
        None if the video cannot be opened.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps > 0:
        duration = frame_count / fps
    else:
        duration = 0
        print("Warning: FPS is zero; duration cannot be calculated.")

    print(f"FPS: {fps}")
    print(f"Frame count: {frame_count}")
    print(f"Resolution: {width} x {height}")
    print(f"Duration: {duration:.2f} seconds")

    success, frame = cap.read()
    if success:
        print(f"Frame shape: {frame.shape}")
        print(f"Frame data type: {frame.dtype}")
    else:
        print("Error: Could not read a frame from the video.")
    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def extract_frames(video_path, num_frames):
    """
    Extract evenly spaced frames using seeking.

    Args:
        video_path (str or Path): Path to the video file.
        num_frames (int): Number of frames to extract.

    Returns:
        tuple: (frames, indices), where frames is a list of BGR arrays
        and indices is a list of int frame numbers. Both are empty on failure.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return [], []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = compute_frame_indices(total, num_frames)

    frames, used = [], []
    for idx in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
            used.append(idx)
        else:
            print(f"Warning: could not read frame {idx} of {video_path}")

    cap.release()
    return frames, used


def extract_frames_sequential(video_path, num_frames):
    """
    Extract evenly spaced frames by reading the video in order, without seeking.

    Args:
        video_path (str or Path): Path to the video file.
        num_frames (int): Number of frames to extract.

    Returns:
        tuple: (frames, indices), same format as extract_frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return [], []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(compute_frame_indices(total, num_frames))

    frames, used = [], []
    counter = 0
    while len(used) < len(wanted):
        success, frame = cap.read()
        if not success:
            break
        if counter in wanted:
            frames.append(frame.copy())
            used.append(counter)
        counter += 1

    cap.release()
    return frames, used


def save_frames(video_path, num_frames, output_folder):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    frames, indices = extract_frames(video_path, num_frames)
    video_id = Path(video_path).stem

    saved = 0
    for frame, idx in zip(frames, indices):
        out_path = output_folder / f"{video_id}_f{idx:06d}.png"
        if cv2.imwrite(str(out_path), frame):
            saved += 1
        else:
            print(f"Warning: failed to write {out_path}")

    if saved != len(indices):
        print(f"Warning: {video_id}: extracted {len(indices)} frames but saved only {saved}")
    return saved


def compare_methods(video_path, num_frames=10):
    """
    Compare seek-based and sequential extraction on one video.

    Args:
        video_path (str or Path): Path to the video file.
        num_frames (int): Number of frames to extract with each method.

    Returns:
        tuple or None: (identical_count, total_count), or None if the
        frame counts or the chosen indices differ.
    """
    frames_seek, idx_seek = extract_frames(video_path, num_frames)
    frames_seq, idx_seq = extract_frames_sequential(video_path, num_frames)

    if len(frames_seek) != len(frames_seq):
        print(f"{video_path}: different counts ({len(frames_seek)} vs {len(frames_seq)})")
        return None

    if idx_seek != idx_seq:
        print(f"{video_path}: different indices\n  seek: {idx_seek}\n  seq:  {idx_seq}")
        return None

    identical = 0
    for a, b in zip(frames_seek, frames_seq):
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
        if diff == 0:
            identical += 1

    return identical, len(frames_seq)


def compare_folder(folder, label, max_videos=5, num_frames=10):
    folder = Path(folder)
    if not folder.exists():
        print(f"\n{label}: folder not found: {folder}")
        return

    video_files = sorted(folder.rglob("*.mp4"))[:max_videos]
    print(f"\n{label}: testing {len(video_files)} videos")

    for video_file in video_files:
        result = compare_methods(video_file, num_frames)
        if result is not None:
            identical, total = result
            print(f"  {video_file.name}: {identical}/{total} identical")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    raw = PROJECT_ROOT / "data" / "raw"
    ff_folder = raw / "ff++" / "original_sequences" / "youtube" / "c23" / "videos"
    out_dir = PROJECT_ROOT / "data" / "test_output" / "183"

    if not ff_folder.exists():
        raise SystemExit(f"FF++ folder not found: {ff_folder}")

    n = save_frames(ff_folder / "183.mp4", 10, out_dir)
    print(f"Saved {n} frames to {out_dir}")

    compare_folder(ff_folder, "FF++ c23 original")
    for name in ["Celeb-real", "Celeb-synthesis", "YouTube-real"]:
        compare_folder(raw / "celeb_df_v2" / name, f"Celeb-DF {name}")