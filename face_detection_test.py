import cv2
import face_recognition
import numpy as np

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    # face_recognition needs RGB, OpenCV gives BGR
    rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])

    # find all faces in the frame
    face_locations = face_recognition.face_locations(rgb_frame)

    # draw a green box around each face
    for (top, right, bottom, left) in face_locations:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    cv2.imshow("Face Detection Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()