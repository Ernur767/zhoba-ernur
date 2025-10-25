# 1)Егер терминалмен жобаны коскыңыз келсе онда бірінші осы жолды(путь к папке) байланыс жасап алыңыз:
# cd "C:\Users\user\Desktop\Ернур\project ernur"
# 2) Одан кейін папкаға жол ашылғанан кейін пайтон кодын қосылу
# python ErnurZhubai.py
#Маңыздысы:
# Жобаны косу ұшін бізде сол жобага қатысты модельдер --> c:\Users\user\Desktop\Ернур\project ernur\models осы папка болуы керек онын ішінде ең маңыздысы
# ол license_plate_detector.pt мен және yolov8n.pt
# Содан кейн бізде plates және plates_output папкалар болады ол папкалар машиналардың қандай екенін және номерін анықтау және сақтау үшін
# маңызды КОД:
from ultralytics import YOLO
import cv2
import easyocr
import os

os.makedirs("plates", exist_ok=True)
reader = easyocr.Reader(['en', 'ru'])

car_model = YOLO('yolov8n.pt')

VIDEO_PATH = r"C:\Users\user\Desktop\Ернур\project ernur\mashina.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Видео ашылмады: {VIDEO_PATH}")
    exit()

cv2.namedWindow("Ernur  ZHOBA YOLO VIEW", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Ernur  ZHOBA YOLO VIEW", 1280, 720)

frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    car_results = car_model.predict(frame, conf=0.4, verbose=False)[0]
    for box in car_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        if cls in [2, 3, 5, 7]:
            label = f"{car_model.names[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.imshow("Ernur  ZHOBA YOLO VIEW", frame)
    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()

