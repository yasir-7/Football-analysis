# object_detection.py
from ultralytics import YOLO
import torch

class ObjectDetector:
    def __init__(self, model_name='yolov8m.pt', conf=0.5):
        # 1) Determine device up front
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # 2) Load the model (medium YOLOv8) as a positional arg
        self.model  = YOLO(model_name)
        # 3) Fuse conv+bn for speed, send to device, and set eval mode
        self.model.fuse()
        self.model.to(self.device)
        self.model.eval()
        # 4) If on GPU, switch to half‐precision
        if self.device == 'cuda':
            self.model.model = self.model.model.half()
        # 5) Confidence threshold
        self.conf = conf

    def detect(self, frame):
        results = self.model(frame, conf=self.conf)[0]
        objs = []
        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            x1, y1, x2, y2 = map(int, box.tolist())
            cls = int(cls)
            if cls == 0:
                objs.append({'type':'person', 'bbox':(x1,y1,x2,y2), 'score':float(conf)})
            elif cls == 32:
                objs.append({'type':'ball',   'bbox':(x1,y1,x2,y2), 'score':float(conf)})
        return objs
