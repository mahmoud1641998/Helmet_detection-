import io
import os
import streamlit as st
from PIL import Image
import pandas as pd

# Import modular helper code
from utils.helpers import initialize_page, load_custom_css, download_samples, save_detection_output
from utils.inference import load_model, run_inference
from utils.visualization import generate_distribution_chart

def main():
    # 1. Initialize page configuration and load styling
    initialize_page()
    load_custom_css()
    
    # 2. Automatically download sample images if missing
    download_samples()
    
    # 3. Sidebar Configuration
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 1.5rem;">
            <span style="font-size: 4rem;">🦺</span>
            <h2 style="color: #f8fafc; margin-top: 0.5rem; margin-bottom: 0;">Safety Sentinel</h2>
            <p style="color: #94a3b8; font-size: 0.9rem;">YOLOv8 Helmet Detection</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    # Navigation
    app_mode = st.sidebar.radio(
        "Navigation Menu",
        ["Dashboard", "Model Information", "Safety Guidelines"]
    )
    
    st.sidebar.markdown("<hr style='border-color: #1e293b;'/>", unsafe_allow_html=True)
    
    # Settings (only active for Dashboard mode)
    if app_mode == "Dashboard":
        st.sidebar.markdown("### ⚙️ Detection Settings")
        conf_threshold = st.sidebar.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.05,
            help="Minimum confidence score required to detect an object."
        )
        iou_threshold = st.sidebar.slider(
            "IoU NMS Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="Intersection-over-Union threshold for Non-Maximum Suppression."
        )
        
        # Clear Cache Button
        if st.sidebar.button("🔄 Clear Inference Cache"):
            st.cache_resource.clear()
            st.success("Cache cleared successfully!")
            
    # Sidebar Model Info Footer
    st.sidebar.markdown("<br><br>", unsafe_allow_html=True)
    st.sidebar.markdown(
        """
        <div style="background-color: #1e293b; padding: 1rem; border-radius: 8px; border: 1px solid #334155;">
            <p style="color: #cbd5e1; font-weight: bold; margin-bottom: 0.3rem; font-size: 0.85rem;">📌 Deployment details</p>
            <p style="color: #94a3b8; font-size: 0.75rem; margin-bottom: 0.2rem;"><b>Model:</b> YOLOv8s (Fine-tuned)</p>
            <p style="color: #94a3b8; font-size: 0.75rem; margin-bottom: 0.2rem;"><b>Classes:</b> Head, Helmet</p>
            <p style="color: #94a3b8; font-size: 0.75rem; margin-bottom: 0;"><b>Platform:</b> Streamlit Cloud</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Load model
    try:
        model = load_model("model/best.pt")
    except FileNotFoundError as e:
        st.error(f"❌ Model Weight Error: {e}")
        st.info("💡 Please ensure that your fine-tuned `best.pt` file is located inside the `model/` folder.")
        return
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return

    # 4. View Page: Dashboard
    if app_mode == "Dashboard":
        # Header banner
        st.markdown(
            """
            <div class="header-container">
                <h1 class="header-title">🦺 HardHat Safety Sentinel Dashboard</h1>
                <p class="header-subtitle">Analyze workplace images in real-time to ensure safety helmet compliance using fine-tuned YOLOv8 neural networks.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Select image source
        img_source = st.radio(
            "Select Image Input Source:",
            ["Use Sample Image", "Upload Custom Image"],
            horizontal=True
        )
        
        image_to_process = None
        orig_filename = ""
        
        if img_source == "Use Sample Image":
            samples = {
                "Construction Site (Mitre)": "sample_images/sample_1.jpg",
                "Workplace Crew (St. Louis)": "sample_images/sample_2.jpg"
            }
            selected_sample = st.selectbox("Choose a sample image:", list(samples.keys()))
            sample_path = samples[selected_sample]
            
            if os.path.exists(sample_path):
                image_to_process = Image.open(sample_path)
                orig_filename = os.path.basename(sample_path)
            else:
                st.error(f"Sample file {sample_path} could not be loaded.")
                
        else:
            uploaded_file = st.file_uploader(
                "Upload a JPG, JPEG, or PNG image",
                type=["jpg", "jpeg", "png"],
                help="Make sure the image has good lighting for accurate detections."
            )
            if uploaded_file is not None:
                try:
                    image_to_process = Image.open(uploaded_file)
                    # Convert to RGB if loaded as RGBA
                    if image_to_process.mode in ("RGBA", "P"):
                        image_to_process = image_to_process.convert("RGB")
                    orig_filename = uploaded_file.name
                except Exception as e:
                    st.error(f"❌ Invalid image file: {e}")
            else:
                st.info("📥 Upload a image above to run predictions.")
                
        # Main processing flow
        if image_to_process is not None:
            # Perform inference
            with st.spinner("⚡ Running YOLOv8 neural network inference..."):
                results = run_inference(
                    model, 
                    image_to_process, 
                    conf_threshold=conf_threshold, 
                    iou_threshold=iou_threshold
                )
                
            # Destructure results
            annotated_image = results["annotated_image"]
            detections_df = results["detections_df"]
            inference_time = results["inference_time_ms"]
            counts = results["counts"]
            
            # Display execution stats
            st.markdown(
                f"<p style='color: #64748b; font-size: 0.9rem; font-style: italic; margin-top: -10px; margin-bottom: 20px;'>"
                f"⚡ Inference completed in <b>{inference_time:.1f} ms</b> on CPU.</p>",
                unsafe_allow_html=True
            )
            
            # Metrics Section
            col_m1, col_m2, col_m3 = st.columns(3)
            
            total_objs = len(detections_df)
            helmets_count = counts.get("helmet", 0)
            heads_count = counts.get("head", 0)
            
            with col_m1:
                st.metric("Total Detections", total_objs)
            with col_m2:
                # Custom green highlighting for helmets
                st.metric("Helmets Detected", helmets_count)
            with col_m3:
                # Warning color styling if heads are detected (no helmets)
                st.metric("Unprotected Heads", heads_count)
                
            # Dynamic Safety Compliance Banner
            if total_objs > 0:
                if heads_count > 0:
                    st.error(
                        f"🚨 **SAFETY ALERT:** {heads_count} unprotected head{'s' if heads_count > 1 else ''} detected! "
                        f"Safety protocols require hardhat compliance on-site."
                    )
                else:
                    st.success("✅ **COMPLIANCE SECURED:** All detected heads are wearing safety helmets.")
            else:
                st.warning("ℹ️ **NO OBJECTS DETECTED:** No worker heads or helmets found in the current frame.")
                
            # Side-by-Side Visualizations
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.subheader("Original Image")
                st.image(image_to_process, use_container_width=True)
            with col_img2:
                st.subheader("Safety Analysis Output")
                st.image(annotated_image, use_container_width=True)
                
            # Analytics and Information Tab panel
            tab1, tab2, tab3 = st.tabs(["📊 Detection Data", "📈 Class Analytics", "💾 Export Detections"])
            
            with tab1:
                st.subheader("Detection Data Summary Table")
                if not detections_df.empty:
                    st.dataframe(detections_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No detections registered with the current confidence settings.")
                    
            with tab2:
                st.subheader("Detected Class Distribution")
                if total_objs > 0:
                    # Clean dictionary format for chart generator
                    chart_counts = {
                        "Helmet": helmets_count,
                        "Head (Unprotected)": heads_count
                    }
                    chart_buf = generate_distribution_chart(chart_counts)
                    st.image(chart_buf, width=500)
                else:
                    st.info("Insufficient detections to plot charts.")
                    
            with tab3:
                st.subheader("Export Reports & Save Outputs")
                col_btn1, col_btn2 = st.columns(2)
                
                # Save to output folder on disk
                saved_path = save_detection_output(annotated_image, orig_filename)
                
                with col_btn1:
                    # Download Annotated Image
                    img_byte_arr = io.BytesIO()
                    annotated_image.save(img_byte_arr, format='JPEG')
                    img_bytes = img_byte_arr.getvalue()
                    
                    st.download_button(
                        label="📥 Download Annotated Image",
                        data=img_bytes,
                        file_name=f"safety_result_{orig_filename}",
                        mime="image/jpeg",
                        key="btn_download_img"
                    )
                    st.caption(f"Will download annotated file and save local copy to outputs folder: `{saved_path}`")
                    
                with col_btn2:
                    # Export CSV
                    if not detections_df.empty:
                        csv_data = detections_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Export Detections (CSV)",
                            data=csv_data,
                            file_name=f"detections_{os.path.splitext(orig_filename)[0]}.csv",
                            mime="text/csv",
                            key="btn_download_csv"
                        )
                        st.caption("Downloads the tabular details showing labels, confidence scores, and bounding boxes.")
                    else:
                        st.button("📥 Export Detections (CSV)", disabled=True)
                        st.caption("No detections available to export.")
                        
    elif app_mode == "Model Information":
        st.markdown(
            """
            <div class="header-container">
                <h1 class="header-title">🧠 YOLOv8 Model Metadata & training Overview</h1>
                <p class="header-subtitle">Explore details regarding dataset splits, hyper-parameters, and accuracy metrics for the fine-tuned network.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Details inside tabs
        info_tab1, info_tab2 = st.tabs(["📋 Model Architecture", "📊 Training Metrics"])
        
        with info_tab1:
            st.markdown(
                """
                ### Fine-tuned YOLOv8s Neural Network
                The model weights embedded in `model/best.pt` represent a custom-trained **YOLOv8 (Small)** detector. 
                
                - **Classes:** 
                  1. `head` (unprotected workers)
                  2. `helmet` (workers wearing safety hardhats)
                - **Input Resolution:** 640x640 pixels
                - **Framework:** PyTorch & Ultralytics
                
                #### Benefits of YOLOv8:
                - **Single-Stage Detection:** Fast inference speeds suitable for real-time video streaming or surveillance applications.
                - **Anchor-Free Design:** Predicts bounding box centers directly rather than offsets from anchors, leading to improved accuracy on small objects.
                - **Decoupled Head:** Separates the classification and regression tasks, improving model convergence rates.
                """
            )
            
        with info_tab2:
            st.markdown(
                """
                ### Custom Dataset splits
                The dataset was downloaded from **Roboflow Universe (hardhat-b12dh version 2)**.
                
                - **Training Images:** 2,739 annotated frames
                - **Validation Images:** 782 annotated frames
                - **Testing Images:** 386 annotated frames
                
                #### Evaluation Benchmarks (Estimates from Notebook)
                - **mAP50:** ~91.5%
                - **mAP50-95:** ~62.3%
                
                You can review the full model training logs, augmentation, and validation curves inside the repository Jupyter notebook: 
                `helmet-detector-with-yolov8-complete-workflow.ipynb`.
                """
            )
            
    elif app_mode == "Safety Guidelines":
        st.markdown(
            """
            <div class="header-container">
                <h1 class="header-title">🛡️ Industrial Safety Regulations</h1>
                <p class="header-subtitle">Understand safety guidelines, workplace compliance procedures, and the role of automated safety detectors.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown(
            """
            ### 🏗️ Why Wear a Hardhat?
            According to the **Occupational Safety and Health Administration (OSHA)**, head injuries represent some of the most critical and frequent hazards in heavy industry, construction, and manufacturing.
            
            #### Core Safety Rules:
            1. **Continuous Wearing:** Hardhats must be worn at all times while present in structural construction zones or heavy manufacturing areas.
            2. **Inspection:** Regularly inspect hardhat shells and suspensions for cracks, dents, or wear. Replace helmets after significant impacts or every 3-5 years.
            3. **Proper Fit:** Adjust suspension bands to ensure secure fits. Never wear baseball caps beneath hardhats as they interfere with suspension protection.
            
            #### Automated Visual Monitoring (AI Sentinel)
            By integrating safety cameras with automated YOLOv8 object detectors, managers can:
            - Receive immediate alerts when workers step into zones without appropriate protection.
            - Track site-wide safety compliance logs over time.
            - Minimize human-errors or blindspots in industrial monitoring.
            """
        )

if __name__ == "__main__":
    main()
