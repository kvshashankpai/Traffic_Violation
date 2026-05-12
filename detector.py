
"""
detector.py — Member 1 deliverable
Two-wheeler detection + rider counting using YOLOv8s.
"""

import cv2
import numpy as np
from ultralytics import YOLO

PERSON_CLASS       = 0
MOTORCYCLE_CLASSES = {3}
CONF_THRESHOLD     = 0.35
IOU_RIDER_THRESH   = 0.15


def compute_overlap(box_person, box_vehicle):
    """Fraction of person box that lies inside vehicle box."""
    xa = max(box_person[0], box_vehicle[0])
    ya = max(box_person[1], box_vehicle[1])
    xb = min(box_person[2], box_vehicle[2])
    yb = min(box_person[3], box_vehicle[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area  = max(1, (box_person[2]-box_person[0]) * (box_person[3]-box_person[1]))
    return inter / area


class VehicleDetector:
    def __init__(self, model_dir: str = "./models"):
        model_path = f"{model_dir}/yolov8s.pt"
        self.model = YOLO(model_path)

    def detect(self, image_path: str):
        """
        Returns list of dicts:
          {
            'vehicle_bbox': [x1,y1,x2,y2],
            'num_riders'  : int,
            'rider_crops' : [np.ndarray, ...],   # upper-body BGR crops
            'rider_bboxes': [[x1,y1,x2,y2], ...]
          }
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")
        h, w = img.shape[:2]

        results = self.model(
            image_path,
            conf=CONF_THRESHOLD,
            verbose=False,
            classes=list(MOTORCYCLE_CLASSES) + [PERSON_CLASS]
        )[0]

        vehicles, persons = [], []
        for box in results.boxes:
            cls  = int(box.cls[0])
            xyxy = box.xyxy[0].tolist()
            if cls in MOTORCYCLE_CLASSES:
                vehicles.append(xyxy)
            elif cls == PERSON_CLASS:
                persons.append(xyxy)

        detections = []
        for vbox in vehicles:
            pad_x = (vbox[2] - vbox[0]) * 0.15
            pad_y = (vbox[3] - vbox[1]) * 0.20
            evbox = [
                max(0, vbox[0] - pad_x),
                max(0, vbox[1] - pad_y),
                min(w, vbox[2] + pad_x),
                min(h, vbox[3] + pad_y * 2),
            ]

            rider_bboxes, rider_crops = [], []
            for pbox in persons:
                if compute_overlap(pbox, evbox) >= IOU_RIDER_THRESH:
                    rider_bboxes.append(pbox)
                    x1, y1, x2, y2 = [int(c) for c in pbox]
                    person_h = y2 - y1
                    head_y2  = min(h, y1 + int(person_h * 0.55))
                    crop = img[y1:head_y2, x1:x2]
                    if crop.size > 0:
                        rider_crops.append(crop)

            detections.append({
                'vehicle_bbox': vbox,
                'num_riders'  : len(rider_bboxes),
                'rider_crops' : rider_crops,
                'rider_bboxes': rider_bboxes,
            })

        return detections
