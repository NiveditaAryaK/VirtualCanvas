from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
drawing_utils = mp.tasks.vision.drawing_utils
hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


def create_hand_landmarker():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Missing model file: "
            f"{MODEL_PATH}\n"
            "Download the MediaPipe hand landmarker model named "
            "'hand_landmarker.task' and place it next to air.draw.py."
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    return HandLandmarker.create_from_options(options)


def main():
    hand_landmarker = create_hand_landmarker()
    cap = cv2.VideoCapture(0)
    prev_x, prev_y = None, None
    canvas = None
    start_time = time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    hand_connections,
                )

                h, w, _ = frame.shape
                index_tip = hand_landmarks[8]
                x = int(index_tip.x * w)
                y = int(index_tip.y * h)

                cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 255, 255), 5)

                prev_x, prev_y = x, y
        else:
            prev_x, prev_y = None, None

        output = cv2.add(frame, canvas)
        cv2.putText(
            output,
            "Press c to clear, q to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Air Draw", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            canvas = np.zeros_like(frame)
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
