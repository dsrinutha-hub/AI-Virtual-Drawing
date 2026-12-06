
import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime



cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)



canvas = np.zeros((720, 1280, 3), dtype=np.uint8)


colors = [
    (0, 0, 255),      # Red
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 255, 255),    # Yellow
    (255, 255, 255)   # White
]

color_names = ["RED", "BLUE", "GREEN", "YELLOW", "WHITE"]

color_index = 0
draw_color = colors[color_index]

brush_size = 8

xp, yp = 0, 0

save_folder = "drawings"

os.makedirs(save_folder, exist_ok=True)

save_message_time = 0




def fingers_up(hand_landmarks):

    fingers = []

    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

  
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):

        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers




def save_drawing():

    white_canvas = np.ones((720, 1280, 3), dtype=np.uint8) * 255

    # Preserve only the drawing
    drawing_mask = np.any(canvas != 0, axis=2)

    white_canvas[drawing_mask] = canvas[drawing_mask]

    filename = datetime.now().strftime("drawing_%Y%m%d_%H%M%S.png")

    filepath = os.path.join(save_folder, filename)

    cv2.imwrite(filepath, white_canvas)

    print("Drawing saved:", filepath)


while True:

    success, frame = cap.read()

    if not success:
        print("Unable to access webcam")
        break

    
    frame = cv2.flip(frame, 1)

    frame = cv2.resize(frame, (1280, 720))

    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

  
    results = hands.process(rgb_frame)

    frame = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

           
            fingers = fingers_up(hand_landmarks)

           
            x = int(hand_landmarks.landmark[8].x * 1280)
            y = int(hand_landmarks.landmark[8].y * 720)

            if fingers == [0, 1, 0, 0, 0]:

                cv2.circle(
                    frame,
                    (x, y),
                    10,
                    draw_color,
                    cv2.FILLED
                )

                if xp == 0 and yp == 0:
                    xp, yp = x, y

                cv2.line(
                    canvas,
                    (xp, yp),
                    (x, y),
                    draw_color,
                    brush_size
                )

                xp, yp = x, y

            
            elif fingers == [0, 1, 1, 0, 0]:

                xp, yp = 0, 0

                color_index = (color_index + 1) % len(colors)

                draw_color = colors[color_index]

                cv2.putText(
                    frame,
                    "COLOR: " + color_names[color_index],
                    (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    draw_color,
                    2
                )

            
            elif fingers == [1, 1, 1, 1, 1]:

                xp, yp = 0, 0

                cv2.putText(
                    frame,
                    "DRAWING STOPPED",
                    (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

            
            elif fingers == [1, 0, 0, 0, 0]:

                xp, yp = 0, 0

                save_drawing()

                
                cv2.waitKey(1000)

            else:

                xp, yp = 0, 0

    else:

        xp, yp = 0, 0

  

    cv2.rectangle(frame, (0, 0), (1280, 100), (30, 30, 30), -1)

    cv2.putText(
        frame,
        "AI VIRTUAL DRAWING",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Color: " + color_names[color_index],
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        draw_color,
        2
    )

    cv2.putText(
        frame,
        "Press C: Clear Canvas | Q: Quit",
        (650, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.imshow("AI Virtual Drawing", frame)


    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

        xp, yp = 0, 0

        print("Canvas cleared")




cap.release()

hands.close()

cv2.destroyAllWindows()