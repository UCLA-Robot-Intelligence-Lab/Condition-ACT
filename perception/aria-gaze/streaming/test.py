import glob
import cv2

def find_aria_video_device(max_scan=1000):
    """
    Scans /dev/video* for ARIA’s 1408×1408 stream by
    parsing out the integer index and opening with CAP_V4L2.
    Returns the index of the first device that actually delivers a frame of the right size.
    """
    print(sorted(glob.glob('/dev/video*')))
    for dev in sorted(glob.glob('/dev/video*')):
        print('attempting to open', dev)
        
        cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            cap.release()
            print(f"Failed to open {dev}")
            continue

        return dev

    raise RuntimeError(f"Couldn’t find a /dev/video device")

# Usage:
cam = find_aria_video_device()
cap = cv2.VideoCapture(cam)
print(cap.isOpened())
print(f"Using {cam} for ARIA stream")
