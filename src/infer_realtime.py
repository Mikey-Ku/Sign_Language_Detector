import argparse, json, time, cv2, numpy as np, torch
from pathlib import Path

try:
    import mediapipe as mp
except Exception as e:
    raise RuntimeError("Install mediapipe first: pip install mediapipe") from e

from src.models.mlp import MLP

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def load_labels(fp):
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True, help="Path to best.pt")
    ap.add_argument("--label-map", type=str, required=True, help="Path to labels.json")
    ap.add_argument("--two-hands", action="store_true", help="Expect up to two hands")
    args = ap.parse_args()

    labels = load_labels(args.label_map)
    num_classes = len(labels)
    input_dim = (2 if args.two_hands else 1) * 21 * 3

    model = MLP(input_dim, num_classes, hidden_sizes=(256,128), dropout=0.0)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    with mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            keypoints = []
            if res.multi_hand_landmarks:
                for hand in res.multi_hand_landmarks[: 2 if args.two_hands else 1]:
                    for lm in hand.landmark:
                        keypoints.extend([lm.x, lm.y, lm.z])
                need = input_dim - len(keypoints)
                if need > 0:
                    keypoints.extend([0.0] * need)

                x = np.array(keypoints, dtype=np.float32)
                m, s = x.mean(), x.std() if x.std() > 1e-6 else 1.0
                x = (x - m) / s
                xt = torch.from_numpy(x).unsqueeze(0)

                with torch.no_grad():
                    logits = model(xt)
                    probs = torch.softmax(logits, dim=1).numpy()[0]
                    pred_idx = int(probs.argmax())
                    pred = labels[pred_idx]
                    conf = float(probs[pred_idx])

                for hand in res.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )
                cv2.putText(frame, f"{pred} ({conf:.2f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (50,220,50), 2)
            else:
                cv2.putText(frame, "No hand", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,255), 2)

            cv2.imshow("ASL Detector", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
