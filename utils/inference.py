import time
import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from utils.visualization import draw_custom_boxes

@st.cache_resource(show_spinner=False)
def load_model(model_path: str = "model/best.pt") -> YOLO:
    """
    Loads and caches the fine-tuned YOLOv8 model to optimize memory and speed.
    
    Args:
        model_path (str): Path to the YOLOv8 model weight file.
        
    Returns:
        YOLO: The loaded YOLO model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weight file not found at: {os.path.abspath(model_path)}")
    return YOLO(model_path)

def run_inference(
    model: YOLO, 
    image: Image.Image, 
    conf_threshold: float = 0.25, 
    iou_threshold: float = 0.45
) -> dict:
    """
    Runs YOLOv8 object detection on a PIL Image and structures the results.
    
    Args:
        model (YOLO): Loaded YOLO model.
        image (Image.Image): Input image.
        conf_threshold (float): Confidence detection threshold.
        iou_threshold (float): Intersection Over Union (IoU) non-max suppression threshold.
        
    Returns:
        dict: A dictionary containing:
            - "annotated_image": PIL Image with bounding boxes drawn.
            - "detections_df": pandas DataFrame summarizing detections.
            - "inference_time_ms": Float value of inference time in milliseconds.
            - "counts": Dict mapping class names to occurrence counts.
    """
    # Measure inference start time
    start_time = time.perf_counter()
    
    # Run the model
    results = model.predict(
        image, 
        conf=conf_threshold, 
        iou=iou_threshold,
        verbose=False
    )[0]
    
    # Measure inference duration
    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000
    
    # Get model class mapping
    class_names = results.names
    
    # Handle boxes, confs, classes
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        # Return empty detections structure
        empty_df = pd.DataFrame(columns=["Class Name", "Confidence Score", "Bounding Box Coordinates [x1, y1, x2, y2]"])
        empty_counts = {name.lower(): 0 for name in class_names.values()}
        return {
            "annotated_image": image,
            "detections_df": empty_df,
            "inference_time_ms": inference_time_ms,
            "counts": empty_counts
        }
    
    # Extract details
    xyxy = boxes.xyxy.cpu().numpy() # [x1, y1, x2, y2]
    conf = boxes.conf.cpu().numpy() # confidence
    cls = boxes.cls.cpu().numpy()     # class ids
    
    # Draw custom aesthetic bounding boxes
    annotated_image = draw_custom_boxes(image, xyxy, conf, cls, class_names)
    
    # Build statistics and DataFrame list
    detection_list = []
    counts = {name.lower(): 0 for name in class_names.values()}
    
    for box, c_conf, c_cls in zip(xyxy, conf, cls):
        cls_id = int(c_cls)
        cls_name = class_names.get(cls_id, f"Class {cls_id}")
        counts[cls_name.lower()] = counts.get(cls_name.lower(), 0) + 1
        
        # Bounding box integer coordinates format
        bbox_coords = [int(coord) for coord in box]
        
        detection_list.append({
            "Class Name": cls_name.capitalize(),
            "Confidence Score": f"{c_conf:.2%}",
            "Bounding Box Coordinates [x1, y1, x2, y2]": str(bbox_coords)
        })
        
    detections_df = pd.DataFrame(detection_list)
    
    return {
        "annotated_image": annotated_image,
        "detections_df": detections_df,
        "inference_time_ms": inference_time_ms,
        "counts": counts
    }
