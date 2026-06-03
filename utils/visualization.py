import io
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def draw_custom_boxes(image: Image.Image, boxes: np.ndarray, confidences: np.ndarray, classes: np.ndarray, names: dict) -> Image.Image:
    """
    Draws highly polished bounding boxes with custom colors and clean labels.
    
    Args:
        image (PIL.Image.Image): The input PIL image.
        boxes (np.ndarray): Bounding box coordinates array of shape (N, 4) containing [x1, y1, x2, y2].
        confidences (np.ndarray): Confidence scores array of shape (N,).
        classes (np.ndarray): Class indices array of shape (N,).
        names (dict): Class names dictionary.
        
    Returns:
        PIL.Image.Image: The annotated PIL image.
    """
    # Convert PIL Image to OpenCV BGR format
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    height, width, _ = img_cv.shape
    
    # Define colors in BGR
    # 0: Head -> Crimson Red (BGR: 60, 76, 231)
    # 1: Helmet -> Emerald Green (BGR: 113, 204, 46)
    # Default -> Blue (BGR: 255, 0, 0)
    color_map = {
        0: (60, 76, 231),
        1: (113, 204, 46)
    }
    
    # Calculate adaptive line thickness and font scale
    thickness = max(2, int(min(height, width) / 250))
    font_scale = max(0.4, min(height, width) / 800.0)
    
    for box, conf, cls_id in zip(boxes, confidences, classes):
        cls_id = int(cls_id)
        color = color_map.get(cls_id, (255, 0, 0))
        
        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, box)
        
        # Draw the main bounding box
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, thickness)
        
        # Format label text
        cls_name = names.get(cls_id, f"Class {cls_id}")
        # Capitalize class name
        cls_name = cls_name.capitalize()
        label = f"{cls_name} {conf:.0%}"
        
        # Calculate text size for background box
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, int(thickness / 2))
        )
        
        # Adjust label placement if it goes out of image bounds
        label_y1 = max(y1 - text_height - 10, 0)
        label_y2 = label_y1 + text_height + 10
        label_x1 = x1
        label_x2 = min(x1 + text_width + 10, width)
        
        # Draw background rectangle for text (semi-transparent)
        sub_img = img_cv[label_y1:label_y2, label_x1:label_x2]
        if sub_img.size > 0:
            rect_img = np.zeros(sub_img.shape, dtype=np.uint8)
            rect_img[:] = color
            # Alpha blending for background box (opacity 0.85)
            blend_img = cv2.addWeighted(sub_img, 0.25, rect_img, 0.75, 0)
            img_cv[label_y1:label_y2, label_x1:label_x2] = blend_img
        
        # Draw the text label
        text_color = (255, 255, 255) # White text
        cv2.putText(
            img_cv,
            label,
            (x1 + 5, label_y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness=max(1, int(thickness / 2)),
            lineType=cv2.LINE_AA
        )
        
    # Convert back to RGB PIL Image
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def generate_distribution_chart(counts_dict: dict) -> io.BytesIO:
    """
    Generates a modern, theme-friendly horizontal bar chart using matplotlib
    representing the distribution of detected classes.
    
    Args:
        counts_dict (dict): A dictionary mapping class names to their detected counts.
        
    Returns:
        io.BytesIO: In-memory byte buffer containing the PNG image of the chart.
    """
    # Set styling
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(6, 2.5), dpi=300)
    
    # Custom color palette matching the UI color scheme
    # 'helmet' -> Emerald Green, 'head' -> Crimson Red
    colors = []
    classes = list(counts_dict.keys())
    counts = list(counts_dict.values())
    
    for cls in classes:
        if cls.lower() == 'helmet':
            colors.append('#2ecc71') # Emerald green
        elif cls.lower() == 'head':
            colors.append('#e74c3c') # Crimson red
        else:
            colors.append('#3498db') # Blue fallback
            
    # Horizontal bar plot
    bars = ax.barh(classes, counts, color=colors, height=0.55, edgecolor='none')
    
    # Remove plot borders
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cccccc')
    ax.spines['bottom'].set_color('#cccccc')
    
    # Clean grid and tick lines
    ax.xaxis.grid(True, linestyle='--', alpha=0.5, color='#e0e0e0')
    ax.yaxis.grid(False)
    ax.set_facecolor('none')
    fig.patch.set_facecolor('none')
    
    # Customize tick label sizes
    ax.tick_params(colors='#333333', labelsize=8)
    
    # Add values on top of bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.1 if width > 0 else 0.05, 
            bar.get_y() + bar.get_height() / 2, 
            f'{int(width)}', 
            va='center', 
            ha='left', 
            fontsize=8, 
            color='#333333',
            fontweight='bold'
        )
        
    # Set limit with some padding
    max_val = max(counts) if counts else 1
    ax.set_xlim(0, max_val + max(1, int(max_val * 0.15)))
    
    # Remove x-axis tick labels if we have value labels
    # Just format it cleanly
    ax.set_xlabel("Detection Count", fontsize=8, color='#333333')
    
    plt.tight_layout()
    
    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    buf.seek(0)
    plt.close()
    return buf
