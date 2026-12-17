
import cv2
import mediapipe as mp
import pyautogui
import time

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

screen_w, screen_h = pyautogui.size()

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

camera = cv2.VideoCapture(0)

previous_x, previous_y = 0, 0
smoothening = 5

connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1_000_000

            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]
                points = []

                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    points.append((x, y))

                for start, end in connections:
                    cv2.line(
                        frame, points[start], points[end],
                        (0, 255, 0), 2
                    )

                for x, y in points:
                    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

                # INDEX FINGER TIP
                index_x, index_y = points[8]

                # CAMERA COORDINATES TO SCREEN COORDINATES
                target_x = int(
                    (index_x / width) * screen_w
                )
                target_y = int(
                    (index_y / height) * screen_h
                )

                # SMOOTH MOVEMENT
                current_x = previous_x + (
                    target_x - previous_x
                ) / smoothening

                current_y = previous_y + (
                    target_y - previous_y
                ) / smoothening

                current_x = max(0, min(screen_w - 1, int(current_x)))
                current_y = max(0, min(screen_h - 1, int(current_y)))

                pyautogui.moveTo(current_x, current_y)

                previous_x = current_x
                previous_y = current_y

                cv2.circle(
                    frame, (index_x, index_y),
                    12, (255, 0, 255), -1
                )

                cv2.putText(
                    frame, "MOUSE CONTROL ACTIVE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

            cv2.imshow("VIRTUAL CONTROL", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
