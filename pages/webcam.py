"""
Webcam-based real-time face detection page
"""
import streamlit as st
import cv2
from utils import VideoProcessor
import time
import numpy as np

st.set_page_config(
    page_title="Webcam Detection",
    page_icon="📹",
    layout="wide"
)

st.title("📹 Real-Time Webcam Detection")
st.markdown("### Detect faces and spoofing in real-time using your webcam")

# Sidebar controls
st.sidebar.header("🎛️ Controls")
confidence_threshold = st.sidebar.slider(
    "Detection Confidence",
    0.0, 1.0, 0.7, 0.05
)

show_landmarks = st.sidebar.checkbox("Show Landmarks", value=True)
show_stats = st.sidebar.checkbox("Show Statistics", value=True)
show_scores = st.sidebar.checkbox("Show Detection Scores", value=True)

# Instructions
with st.expander("📖 Instructions", expanded=False):
    st.markdown("""
    1. Click "Start Webcam" to begin
    2. Position your face in front of the camera
    3. Green box = Real face ✅
    4. Red box = Spoofed face (photo/screen) ❌
    5. Click "Stop Webcam" when done
    """)

# Webcam control
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    run_webcam = st.checkbox("🎥 Start Webcam", value=False)

# Video frame placeholder
FRAME_WINDOW = st.empty()

# Stats placeholder
if show_stats:
    stats_placeholder = st.empty()

if run_webcam:
    st.success("✅ Webcam is active. Uncheck to stop.")
    
    # Initialize video processor
    processor = VideoProcessor(confidence_threshold=confidence_threshold)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Cannot access webcam. Please check:")
        st.markdown("""
        - Camera permissions in System Preferences
        - No other application is using the camera
        - Camera is properly connected
        """)
    else:
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        fps_start_time = time.time()
        fps_frame_count = 0
        fps_display = 0
        
        while run_webcam:
            ret, frame = cap.read()
            
            if not ret:
                st.error("❌ Failed to grab frame from webcam")
                break
            
            # Process frame
            annotated_frame, results = processor.process_frame(
                frame,
                show_landmarks=show_landmarks
            )
            
            # Calculate FPS
            fps_frame_count += 1
            if fps_frame_count >= 10:
                fps_end_time = time.time()
                fps_display = fps_frame_count / (fps_end_time - fps_start_time)
                fps_start_time = time.time()
                fps_frame_count = 0
            
            # Draw FPS on frame
            cv2.putText(
                annotated_frame,
                f"FPS: {fps_display:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Draw face count
            cv2.putText(
                annotated_frame,
                f"Faces: {len(results)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Draw detailed scores if enabled
            if show_scores and results:
                for result in results:
                    x, y, w, h = result['box']
                    score = result['score']
                    
                    # Draw score bar
                    bar_width = int(w * score)
                    bar_color = (0, 255, 0) if result['is_real'] else (0, 0, 255)
                    
                    # Score bar background
                    cv2.rectangle(
                        annotated_frame,
                        (x, y + h + 5),
                        (x + w, y + h + 15),
                        (50, 50, 50),
                        -1
                    )
                    
                    # Score bar filled
                    cv2.rectangle(
                        annotated_frame,
                        (x, y + h + 5),
                        (x + bar_width, y + h + 15),
                        bar_color,
                        -1
                    )
                    
                    # Show additional details if available
                    if 'details' in result and result['details']:
                        details = result['details']
                        screen_score = details.get('screen_score', 0)
                        
                        # Screen artifact warning
                        if screen_score > 0.5:
                            cv2.putText(
                                annotated_frame,
                                "SCREEN DETECTED",
                                (x, y - 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 165, 255),
                                2
                            )
            
            # Convert BGR to RGB for Streamlit
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # Display frame
            FRAME_WINDOW.image(frame_rgb, channels="RGB", use_column_width=True)
            
            # Display statistics
            if show_stats:
                stats = processor.get_stats()
                
                # Create a nice stats display
                stats_text = f"""
                **📊 Session Statistics:**
                - Total Frames: {stats['total_frames']}
                - Faces Detected: {stats['faces_detected']}
                - Real Faces: {stats['real_faces']} ✅
                - Spoofed Faces: {stats['fake_faces']} ❌
                - Current FPS: {fps_display:.1f}
                """
                
                stats_placeholder.info(stats_text)
            
            # Small delay to prevent overload
            time.sleep(0.01)
        
        cap.release()
else:
    st.info("👆 Check the box above to start webcam detection")
    
    # Show placeholder image
    placeholder = np.ones((480, 640, 3), dtype=np.uint8) * 30
    cv2.putText(
        placeholder,
        "Webcam feed will appear here",
        (120, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )
    FRAME_WINDOW.image(placeholder, channels="RGB", use_column_width=True)

# Additional info section (OUTSIDE the webcam loop)
st.markdown("---")

with st.expander("📊 Understanding Detection Scores"):
    st.markdown("""
    **Anti-Spoofing Score Ranges:**
    
    - **0.70 - 1.0**: 🟢 **Definitely Real**
      - Live person in front of camera
      - Good lighting and camera quality
    
    - **0.45 - 0.70**: 🟡 **Probably Real** (Adaptive threshold)
      - Might be affected by webcam quality
      - Lighting conditions matter
      - Most real faces fall here with webcams
    
    - **0.25 - 0.45**: 🟠 **Uncertain** (Use with caution)
      - Could be real face with poor conditions
      - Or sophisticated fake
      - Manual verification recommended
    
    - **0.0 - 0.25**: 🔴 **Definitely Fake**
      - Printed photo
      - Screen display
      - Video replay
    
    **Tips for Better Detection:**
    - ✅ Face camera directly
    - ✅ Use good lighting (front-lit, not backlit)
    - ✅ Stay at arm's length from camera
    - ✅ Remove glasses if getting false positives
    - ✅ Clean camera lens
    
    **Testing Fake Detection:**
    - Show a printed photo to the camera
    - Display a photo on your phone screen
    - Play a video on another device
    """)

with st.expander("🧪 Test Instructions"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Test with Phone Photo:**
        1. Take a photo of yourself
        2. Display it on your phone
        3. Show phone to webcam
        4. Should detect as FAKE (red box)
        """)
    
    with col2:
        st.markdown("""
        **Test with Real Face:**
        1. Position yourself in front of camera
        2. Face directly at camera
        3. Ensure good lighting
        4. Should detect as REAL (green box)
        """)
