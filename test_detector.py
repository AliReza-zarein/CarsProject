import cv2

from config import YOLO_CONFIDENCE, YOLO_MODEL_PATH
from src.detectors import CenterCropDetector, YoloLogoDetector

image = cv2.imread("nissan_sentra_2014_7.jpg")

detector = YoloLogoDetector(
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE,
)

crop, bbox = detector.detect(image)

if bbox is None:

    print("YOLO failed -> CenterCrop")

    crop, bbox = CenterCropDetector().detect(image)

x1, y1, x2, y2 = bbox

cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow("Detection", image)

cv2.imshow("Crop", crop)

cv2.waitKey(0)