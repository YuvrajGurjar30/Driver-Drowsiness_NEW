from scipy.spatial import distance
from pygame import mixer
import mediapipe as mp
import cv2


mixer.init()
mixer.music.load("faaa.wav")


def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear



thresh = 0.17
frame_check = 35
flag = 0



mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    max_num_faces=1
)


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]



cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            leftEye = []
            rightEye = []

            
            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                leftEye.append((x, y))

           
            for idx in RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                rightEye.append((x, y))


            
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)

            ear = (leftEAR + rightEAR) / 2.0


           
            for point in leftEye:
                cv2.circle(frame, point, 2, (0,255,0), -1)

            for point in rightEye:
                cv2.circle(frame, point, 2, (0,255,0), -1)


            if ear < thresh:

                flag += 1
                print(flag)

                if flag >= frame_check:

                    cv2.putText(
                        frame,
                        "******** ALERT! ********",
                        (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,0,255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "******** ALERT! ********",
                        (10,325),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,0,255),
                        2
                    )

                    if not mixer.music.get_busy():
                        mixer.music.play()

            else:
                flag = 0


    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()