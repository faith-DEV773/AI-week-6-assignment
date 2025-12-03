# Minimal Pi camera loop (use picamera2 or OpenCV)
import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter

IMG_SIZE = (160, 160)
labels = [line.strip() for line in open("labels.txt")]

interpreter = Interpreter(model_path="model_int8.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret: break
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), IMG_SIZE)
    inp = (img.astype(np.float32) / 1.0)  # if uint8 model, scale appropriately
    inp = (inp * 255).astype(np.uint8)[None, ...]
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    cls = int(np.argmax(preds))
    prob = preds[cls] / 255.0
    cv2.putText(frame, f"{labels[cls]} ({prob:.2f})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Recyclables", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release()
cv2.destroyAllWindows()