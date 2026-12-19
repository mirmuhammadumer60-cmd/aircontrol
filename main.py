
import cv2
import mediapipe as mp
import pyautogui
import time
import math

# ---------------- SETTINGS ----------------

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

screen_w, screen_h = pyautogui.size()

camera = cv2.VideoCapture(0)

mode = "HAND"

smoothening = 4
frame_margin = 0.15
previous_x, previous_y = 0, 0

right_pinching = False
left_pinching = False
double_pinching = False
scroll_previous_y = None
scroll_previous_time = None
scroll_accumulator = 0.0
scroll_base_sensitivity = 320
scroll_acceleration = 4.0
scroll_acceleration_threshold = 0.05
scroll_max_multiplier = 5.0
left_mouse_down = False


def release_left_mouse():
    global left_mouse_down

    if left_mouse_down:
        pyautogui.mouseUp()
        left_mouse_down = False

# ---------------- MEDIAPIPE MODELS ----------------

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

hand_options = Vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=Vision.RunningMode.VIDEO,
    num_hands=1
)

face_options = Vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=Vision.RunningMode.VIDEO,
    num_faces=1
)

connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# ---------------- EYE TRACKING FUNCTION ----------------

def get_eye_position(face, width, height):

    # Iris centres
    left_iris = face[468]
    right_iris = face[473]

    # Eye corners
    left_outer = face[33]
    left_inner = face[133]

    right_inner = face[362]
    right_outer = face[263]

    # Horizontal eye position
    left_x = (
        (left_iris.x - left_outer.x) /
        (left_inner.x - left_outer.x)
    )

    right_x = (
        (right_iris.x - right_inner.x) /
        (right_outer.x - right_inner.x)
    )

    gaze_x = (left_x + right_x) / 2

    # Vertical eye position
    left_top = face[159].y
    left_bottom = face[145].y

    right_top = face[386].y
    right_bottom = face[374].y

    left_y = (
        (left_iris.y - left_top) /
        (left_bottom - left_top)
    )

    right_y = (
        (right_iris.y - right_top) /
        (right_bottom - right_top)
    )

    gaze_y = (left_y + right_y) / 2

    # Map eye position to screen
    gaze_x = (gaze_x - 0.20) / 0.60
    gaze_y = (gaze_y - 0.20) / 0.60

    gaze_x = max(0, min(1, gaze_x))
    gaze_y = max(0, min(1, gaze_y))

    return (
        int(gaze_x * (screen_w - 1)),
        int(gaze_y * (screen_h - 1))
    )


# ---------------- MAIN PROGRAM ----------------

try:

    with Vision.HandLandmarker.create_from_options(
        hand_options
    ) as hand_detector:

        with Vision.FaceLandmarker.create_from_options(
            face_options
        ) as face_detector:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = time.monotonic_ns() // 1_000_000

                # KEYBOARD CONTROLS
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("e"):
                    release_left_mouse()
                    left_pinching = False
                    right_pinching = False
                    double_pinching = False
                    mode = "EYE"
                    scroll_previous_y = None
                    scroll_previous_time = None
                    scroll_accumulator = 0.0
                    print("EYE CONTROL ENABLED")

                elif key == ord("h"):
                    release_left_mouse()
                    left_pinching = False
                    right_pinching = False
                    double_pinching = False
                    mode = "HAND"
                    scroll_previous_y = None
                    scroll_previous_time = None
                    scroll_accumulator = 0.0
                    print("HAND CONTROL ENABLED")

                # ---------------- HAND MODE ----------------

                if mode == "HAND":

                    result = hand_detector.detect_for_video(
                        mp_image, timestamp
                    )

                    if result.hand_landmarks:

                        hand = result.hand_landmarks[0]

                        points = []

                        for landmark in hand:
                            x = int(landmark.x * width)
                            y = int(landmark.y * height)
                            points.append((x, y))

                        # Draw hand skeleton
                        for start, end in connections:
                            cv2.line(
                                frame,
                                points[start],
                                points[end],
                                (0, 255, 0),
                                2
                            )

                        for x, y in points:
                            cv2.circle(
                                frame,
                                (x, y),
                                4,
                                (0, 0, 255),
                                -1
                            )

                        thumb = hand[4]
                        index = hand[8]
                        middle = hand[12]

                        index_x, index_y = points[8]
                        thumb_x, thumb_y = points[4]

                        # Index and middle stay straight while the ring finger
                        # selects scrolling or the repositioning clutch.
                        index_middle_extended = all(
                            hand[tip].y < hand[pip].y < hand[mcp].y
                            for tip, pip, mcp in (
                                (8, 6, 5),
                                (12, 10, 9),
                            )
                        )
                        ring_extended = (
                            hand[16].y < hand[14].y < hand[13].y
                        )
                        scrolling = index_middle_extended and ring_extended
                        scroll_clutch = (
                            index_middle_extended
                            and hand[16].y > hand[14].y
                        )

                        # Thumb + index pinch
                        left_distance = math.hypot(
                            thumb.x - index.x,
                            thumb.y - index.y
                        )

                        # Thumb + middle pinch
                        right_distance = math.hypot(
                            thumb.x - middle.x,
                            thumb.y - middle.y
                        )

                        if scrolling:
                            release_left_mouse()
                            left_pinching = False
                            right_pinching = False
                            double_pinching = False
                            scroll_y = (
                                hand[8].y + hand[12].y + hand[16].y
                            ) / 3

                            if (
                                scroll_previous_y is not None
                                and scroll_previous_time is not None
                            ):
                                elapsed = max(
                                    (timestamp - scroll_previous_time) / 1000.0,
                                    1 / 120,
                                )
                                scroll_delta = scroll_previous_y - scroll_y
                                scroll_speed = abs(scroll_delta) / elapsed
                                speed_multiplier = min(
                                    scroll_max_multiplier,
                                    1
                                    + max(
                                        0.0,
                                        scroll_speed
                                        - scroll_acceleration_threshold,
                                    )
                                    * scroll_acceleration,
                                )
                                sensitivity = (
                                    scroll_base_sensitivity * speed_multiplier
                                )
                                scroll_accumulator += (
                                    scroll_delta * sensitivity
                                )
                                scroll_amount = int(scroll_accumulator)
                                if scroll_amount:
                                    pyautogui.scroll(scroll_amount)
                                    scroll_accumulator -= scroll_amount

                            scroll_previous_y = scroll_y
                            scroll_previous_time = timestamp
                            status = "THREE-FINGER SCROLL"
                            color = (255, 0, 255)
                        elif scroll_clutch:
                            release_left_mouse()
                            left_pinching = False
                            right_pinching = False
                            double_pinching = False
                            scroll_previous_y = None
                            scroll_previous_time = None
                            scroll_accumulator = 0.0
                            status = "SCROLL PAUSED - RESET HAND"
                            color = (0, 165, 255)
                        else:
                            scroll_previous_y = None
                            scroll_previous_time = None
                            scroll_accumulator = 0.0

                            # Cursor movement with frame margin (Thumb is the main cursor)
                            margin_x = int(width * frame_margin)
                            margin_y = int(height * frame_margin)

                            norm_x = (thumb_x - margin_x) / (width - 2 * margin_x)
                            norm_y = (thumb_y - margin_y) / (height - 2 * margin_y)

                            norm_x = max(0.0, min(1.0, norm_x))
                            norm_y = max(0.0, min(1.0, norm_y))

                            target_x = int(norm_x * screen_w)
                            target_y = int(norm_y * screen_h)

                            current_x = previous_x + (
                                target_x - previous_x
                            ) / smoothening

                            current_y = previous_y + (
                                target_y - previous_y
                            ) / smoothening

                            current_x = max(
                                0, min(screen_w - 1, int(current_x))
                            )

                            current_y = max(
                                0, min(screen_h - 1, int(current_y))
                            )

                            pyautogui.moveTo(
                                current_x, current_y
                            )

                            previous_x = current_x
                            previous_y = current_y

                            status = (
                                "DRAGGING"
                                if left_mouse_down
                                else "HAND MOUSE ACTIVE"
                            )
                            color = (0, 255, 0)

                            # DOUBLE CLICK (Thumb + Index + Middle all together)
                            if left_distance < 0.045 and right_distance < 0.045 and not double_pinching:
                                release_left_mouse()
                                pyautogui.doubleClick()
                                double_pinching = True
                                left_pinching = True
                                right_pinching = True
                                status = "DOUBLE CLICK"
                                color = (0, 0, 255)

                            elif left_distance > 0.075 or right_distance > 0.075:
                                double_pinching = False

                            # LEFT CLICK (Thumb + Index pinch)
                            if not double_pinching and left_distance < 0.045 and not left_pinching:
                                pyautogui.mouseDown()
                                left_mouse_down = True
                                left_pinching = True
                                status = "DRAGGING"
                                color = (255, 255, 0)

                            if left_distance > 0.075:
                                release_left_mouse()
                                left_pinching = False

                            # RIGHT CLICK (Thumb + Middle pinch)
                            if not double_pinching and right_distance < 0.045 and not right_pinching:
                                pyautogui.rightClick()
                                right_pinching = True
                                status = "RIGHT CLICK"
                                color = (0, 255, 255)

                            if right_distance > 0.075:
                                right_pinching = False

                        cv2.circle(
                            frame,
                            (thumb_x, thumb_y),
                            10,
                            (255, 0, 255),
                            -1
                        )

                    else:
                        release_left_mouse()
                        left_pinching = False
                        right_pinching = False
                        double_pinching = False
                        scroll_previous_y = None
                        scroll_previous_time = None
                        scroll_accumulator = 0.0
                        status = "SHOW YOUR HAND"
                        color = (0, 0, 255)

                # ---------------- EYE MODE ----------------

                else:

                    face_result = face_detector.detect_for_video(
                        mp_image, timestamp
                    )

                    if face_result.face_landmarks:

                        face = face_result.face_landmarks[0]

                        gaze_x, gaze_y = get_eye_position(
                            face, width, height
                        )

                        # Smooth eye cursor
                        current_x = previous_x + (
                            gaze_x - previous_x
                        ) / 3

                        current_y = previous_y + (
                            gaze_y - previous_y
                        ) / 3

                        current_x = max(
                            0, min(screen_w - 1, int(current_x))
                        )

                        current_y = max(
                            0, min(screen_h - 1, int(current_y))
                        )

                        pyautogui.moveTo(
                            current_x, current_y
                        )

                        previous_x = current_x
                        previous_y = current_y

                        cv2.putText(
                            frame,
                            "EYES DETECTED",
                            (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                        status = "EYE CONTROL ACTIVE"
                        color = (255, 0, 255)

                    else:

                        status = "FACE NOT DETECTED"
                        color = (0, 0, 255)

                # ---------------- DISPLAY ----------------

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    "SCROLL: 3 FINGERS | RESET: CURL RING | E:EYE H:HAND Q:QUIT",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "VIRTUAL CONTROL",
                    frame
                )

finally:

    try:
        release_left_mouse()
    finally:
        camera.release()
        cv2.destroyAllWindows()

        print("VIRTUAL CONTROL CLOSED")
