import cv2
import numpy as np
import argparse
import csv
from collections import deque
from dataclasses import dataclass, field

# Defining classes
@dataclass
class TrackedVehicle:
    object_id: int
    centroid: tuple
    counted: bool = False
    trail: deque = field(default_factory=deque)  # ✅ FIXED for Python 3.13


# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Path to input video file")
parser.add_argument("--out", required=True, help="Path to save annotated output video")
parser.add_argument("--csv", required=True, help="Path to save vehicle counts CSV")
parser.add_argument("--count-line", type=int, required=True, help="Position of counting line (y for horizontal, x for vertical)")
parser.add_argument("--orientation", choices=["horizontal", "vertical"], default="horizontal", help="Counting line orientation")
parser.add_argument("--display", action="store_true", help="Show video during processing")
args = parser.parse_args()

# Video details
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    print(f"Error: Cannot open video {args.video}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(args.out, fourcc, fps, (width, height))

fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

# Tracking & Counting
vehicle_id = 0
vehicles = {}
total_count = 0

# Setting up csv
with open(args.csv, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Frame", "Count"])

frame_num = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    fgmask = fgbg.apply(frame)
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    fgmask = cv2.medianBlur(fgmask, 5)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    current_centroids = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 500:  # Filter noise
            x, y, w, h = cv2.boundingRect(cnt)
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            current_centroids.append((cx, cy))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    for centroid in current_centroids:
        matched = False
        for v in vehicles.values():
            if np.linalg.norm(np.array(v.centroid) - np.array(centroid)) < 50:
                v.centroid = centroid
                v.trail.append(centroid)
                if len(v.trail) > 20:
                    v.trail.popleft()
                matched = True
                break
        if not matched:
            vehicles[vehicle_id] = TrackedVehicle(vehicle_id, centroid)
            vehicle_id += 1
            
    if args.orientation == "horizontal":
        cv2.line(frame, (0, args.count_line), (width, args.count_line), (0, 0, 255), 2)
    else:
        cv2.line(frame, (args.count_line, 0), (args.count_line, height), (0, 0, 255), 2)

    # Counting vehicles
    for v in vehicles.values():
        if not v.counted:
            if args.orientation == "horizontal" and v.centroid[1] > args.count_line:
                v.counted = True
                total_count += 1
            elif args.orientation == "vertical" and v.centroid[0] > args.count_line:
                v.counted = True
                total_count += 1

    # Tails and ID
    for v in vehicles.values():
        for i in range(1, len(v.trail)):
            cv2.line(frame, v.trail[i - 1], v.trail[i], (255, 0, 0), 2)
        cv2.putText(frame, str(v.object_id), v.centroid, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.putText(frame, f"Count: {total_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    # Saving frame
    out.write(frame)

    # Display
    if args.display:
        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Log progress
    if frame_num % 50 == 0:
        print(f"Processed {frame_num} frames... Current Count: {total_count}")

# Saving count to csv
with open(args.csv, "a", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([frame_num, total_count])

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Done! Total Vehicles Counted: {total_count}")
