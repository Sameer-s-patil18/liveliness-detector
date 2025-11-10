"""
Batch image upload and processing page
"""
import streamlit as st
from utils import MTCNNDetector, AntiSpoofing
import cv2
import numpy as np
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="Batch Processing",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Batch Image Processing")
st.markdown("### Upload multiple images for batch analysis")

# Sidebar
st.sidebar.header("⚙️ Batch Settings")
confidence_threshold = st.sidebar.slider(
    "Detection Confidence",
    0.0, 1.0, 0.7, 0.05
)

max_images = st.sidebar.number_input(
    "Maximum Images",
    min_value=1,
    max_value=50,
    value=10
)

# Upload multiple files
uploaded_files = st.file_uploader(
    "Choose image files",
    type=['jpg', 'jpeg', 'png'],
    accept_multiple_files=True,
    help=f"Upload up to {max_images} images"
)

if uploaded_files:
    if len(uploaded_files) > max_images:
        st.warning(f"⚠️ Only processing first {max_images} images")
        uploaded_files = uploaded_files[:max_images]
    
    st.success(f"✅ Loaded {len(uploaded_files)} image(s)")
    
    # Process button
    if st.button("🚀 Process All Images", type="primary"):
        detector = MTCNNDetector(confidence_threshold)
        antispoofing = AntiSpoofing()
        
        results_data = []
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {idx+1}/{len(uploaded_files)}: {uploaded_file.name}")
            
            # Load image
            image = Image.open(uploaded_file)
            img_array = np.array(image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Detect faces
            faces = detector.detect_faces(img_bgr)
            
            # Process each face
            for face_idx, face in enumerate(faces):
                face_region = detector.extract_face_region(img_bgr, face['box'])
                
                if face_region.size > 0:
                    is_real, score = antispoofing.check_liveness(face_region)
                    
                    results_data.append({
                        'Image': uploaded_file.name,
                        'Face': face_idx + 1,
                        'Verdict': 'REAL' if is_real else 'SPOOFED',
                        'Score': f"{score:.3f}",
                        'Confidence': f"{face['confidence']:.3f}"
                    })
            
            # Update progress
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        status_text.text("✅ Processing complete!")
        
        # Display results table
        if results_data:
            st.subheader("📊 Results Summary")
            df = pd.DataFrame(results_data)
            st.dataframe(df, use_container_width=True)
            
            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Images", len(uploaded_files))
            
            with col2:
                st.metric("Faces Detected", len(results_data))
            
            with col3:
                real_count = sum(1 for r in results_data if r['Verdict'] == 'REAL')
                st.metric("Real Faces", real_count)
            
            with col4:
                fake_count = sum(1 for r in results_data if r['Verdict'] == 'SPOOFED')
                st.metric("Spoofed Faces", fake_count)
            
            # Download CSV
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="batch_results.csv",
                mime="text/csv"
            )
        else:
            st.warning("⚠️ No faces detected in any of the uploaded images")
