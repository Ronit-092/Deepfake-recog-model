import cv2
import numpy as np
def inspect_video(video_path):
    """
    Inspect a video file and print its basic properties.

    Opens the video using OpenCV, checks whether it opened successfully,
    prints FPS, frame count, resolution, duration, and information about
    the first frame. Releases the video capture object before returning.

    Args:
        video_path (str): Path to the video file.

    Returns:
        None: This function prints video information and does not return a value.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    fps=cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps>0:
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

def extract_frames(video_path, num_frames):
    """
    Extract a specified number of evenly spaced frames from a video.

    Args:
        video_path (str): Path to the input video file.
        num_frames (int): Number of frames to extract.

    Returns:
        list: A list of extracted video frames as NumPy arrays.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return frames
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print("Error: Video has no readable frames.")
        cap.release()
        return frames

    if num_frames <= 0:
        print("Error: num_frames must be greater than zero.")
        cap.release()
        return frames

    num_frames = min(num_frames, total_frames)
    
    frame_indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()
        if success:
            frames.append(frame)
    cap.release()
    return frames





if __name__ == "__main__":
    video_path = "data/raw/ff++/original_sequences/youtube/c23/videos/183.mp4"

    # Inspect the video first
    inspect_video(video_path)

    # Extract 10 evenly spaced frames
    frames = extract_frames(video_path, 10)

    print(f"Number of frames extracted: {len(frames)}")

    if frames:
        print(f"First frame shape: {frames[0].shape}")
        print(f"First frame data type: {frames[0].dtype}")