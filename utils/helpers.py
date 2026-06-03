import os
import urllib.request
import streamlit as st
from PIL import Image

def initialize_page() -> None:
    """
    Initializes the Streamlit page with custom page title, icon, layout,
    and collapses the sidebar by default for a clean presentation.
    """
    st.set_page_config(
        page_title="HardHat Safety Sentinel",
        page_icon="🦺",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def load_custom_css(css_path: str = "assets/custom.css") -> None:
    """
    Loads custom CSS from the specified file and injects it into the Streamlit app.
    
    Args:
        css_path (str): The relative path to the CSS file.
    """
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            css_content = f.read()
            st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    else:
        # Fallback inline basic styles if custom.css is missing
        st.markdown(
            """
            <style>
            .stButton>button {
                border-radius: 8px;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

def download_samples(sample_dir: str = "sample_images") -> None:
    """
    Downloads high-quality public domain sample images for helmet detection
    if the sample_images folder is empty or files are missing.
    
    Args:
        sample_dir (str): The directory to save sample images in.
    """
    os.makedirs(sample_dir, exist_ok=True)
    
    samples = {
        "sample_1.jpg": "https://images.unsplash.com/photo-1578328819058-b69f3a3b0f6b?auto=format&fit=crop&q=80&w=640",
        "sample_2.jpg": "https://images.unsplash.com/photo-1504307651254-35680f356dfd?auto=format&fit=crop&q=80&w=640"
    }
    
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
    
    for filename, url in samples.items():
        file_path = os.path.join(sample_dir, filename)
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            try:
                # Use Request with headers to avoid HTTP 403 Forbidden from Wikimedia
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req) as response:
                    with open(file_path, 'wb') as out_file:
                        out_file.write(response.read())
            except Exception as e:
                # Log error silently or display warning in streamlit if in app context
                print(f"Failed to download {filename}: {e}")

def save_detection_output(image: Image.Image, filename: str, output_dir: str = "outputs") -> str:
    """
    Saves the annotated image to the outputs directory.
    
    Args:
        image (PIL.Image.Image): The annotated image to save.
        filename (str): The name of the file to save.
        output_dir (str): The directory to save the image in.
        
    Returns:
        str: The path to the saved image.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"detected_{filename}")
    image.save(save_path)
    return save_path
