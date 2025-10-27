import os
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

try:
    import mediapipe as mp
except Exception as e:
    raise RuntimeError("Install mediapipe first: pip install mediapipe") from e

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def ensure_dirs(base_out):
    csv_dir = Path(base_out) / "csv"
    img_dir = Path(base_out) / "images"
    csv_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    return csv_dir, img_dir

def collect_class(cap, hands, label, samples, csv_dir, img_dir, draw=True, delay_ms=20):
    rows = []
    sample_idx = 0
    print(f"[INFO] Collecting class '{label}'... Show the sign to the camera.")
    time.sleep(1.0)
    last_save = time.time()
    while sample_idx < samples:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Can't read frame.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        keypoints = []
        if res.multi_hand_landmarks:
            hand_landmarks = res.multi_hand_landmarks[:2]
            for hand in hand_landmarks:
                for lm in hand.landmark:
                    keypoints.extend([lm.x, lm.y, lm.z])
            if len(res.multi_hand_landmarks) == 1:
                keypoints.extend([0.0] * (21*3))
        else:
            cv2.putText(frame, "Show your hand clearly", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.imshow("Collect", frame)
            if cv2.waitKey(delay_ms) & 0xFF == 27:
                return
            continue

        if draw and res.multi_hand_landmarks:
            for hand in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        if time.time() - last_save > 0.3:
            img_path = img_dir / f"{label}_{int(time.time()*1000)}.jpg"
            cv2.imwrite(str(img_path), frame)
            last_save = time.time()

        rows.append(keypoints + [label])
        sample_idx += 1

        cv2.putText(frame, f"Class {label}  {sample_idx}/{samples}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (50,220,50), 2)
        cv2.imshow("Collect", frame)
        if cv2.waitKey(delay_ms) & 0xFF == 27:
            break

    df = pd.DataFrame(rows)
    num_coords = 2 * 21 * 3
    cols = [f"k{i}" for i in range(num_coords)] + ["label"]
    df.columns = cols
    csv_path = csv_dir / f"{label}_{int(time.time())}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved {len(df)} rows to {csv_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/landmarks", help="Output base directory")
    parser.add_argument("--classes", nargs="+", required=True, help="Class labels to collect (e.g., A B C)")
    parser.add_argument("--samples-per-class", type=int, default=200)
    parser.add_argument("--append", action="store_true", help="Append to existing dataset")
    args = parser.parse_args()

    csv_dir, img_dir = ensure_dirs(args.out)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam 0")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,
    ) as hands:
        for label in args.classes:
            collect_class(cap, hands, label, args.samples_per_class, csv_dir, img_dir)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
