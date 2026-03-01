🎭 Face & Eye Detection System
📋 Project Overview
A real-time computer vision application that detects faces and eyes using your webcam. Built with Python, OpenCV, and NumPy, this project demonstrates fundamental AI/computer vision concepts in action.

✨ Features
Real-time Face Detection - Identifies faces in live camera feed

Eye Detection - Locates eyes within detected faces

Eye Counting - Tracks total eyes detected in real-time

Visual Feedback - Color-coded rectangles (green for faces, blue for eyes)

Screenshot Capture - Save detection results with a single keypress

Performance Metrics - Real-time counters and statistics

Simple Controls - Intuitive keyboard shortcuts

🛠️ Technology Stack
Python 3.11 - Programming language

OpenCV 4.8.1 - Computer vision library

NumPy 1.24.3 - Numerical computing engine

Haar Cascades - Pre-trained machine learning models for detection

📁 Project Structure
text
FaceEyeDetect/
├── main.py              # Main application file
├── requirements.txt     # Python dependencies
├── venv/               # Virtual environment (auto-generated)
├── detection_screenshot.jpg  # Sample output (auto-generated)
└── README.md           # This file
🚀 Installation & Setup
Prerequisites
Python 3.11 or later

Webcam

Windows/Mac/Linux

Step-by-Step Setup
Create project folder:

bash
mkdir FaceEyeDetect
cd FaceEyeDetect
Create requirements.txt:

txt
opencv-python==4.8.1.78
numpy==1.24.3
Create virtual environment:

bash
python -m venv venv
Activate virtual environment:

Windows: venv\Scripts\activate

Mac/Linux: source venv/bin/activate

Install dependencies:

bash
pip install -r requirements.txt
Copy the main.py code (provided below)

💻 Usage
Running the Application
bash
python main.py
Controls
'q' - Quit the application

's' - Save screenshot as detection_screenshot.jpg

What to Expect
A window will open showing your webcam feed

Green rectangles will appear around detected faces

Blue rectangles will appear around detected eyes

Real-time counters will display:

Current faces detected

Current eyes detected

Total faces seen

Total eyes seen

Press 'q' to exit the application

📝 Code Implementation
UPDATED Main Script with Eye Counting (main.py)
python
import cv2
import time

print("🎭 Face & Eye Detection with Counting")
print("======================================")
print("Controls:")
print("  'q' - Quit application")
print("  's' - Save screenshot")
print("  'r' - Reset counters")
print("======================================")

# Load pre-trained Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Counters
current_faces = 0
current_eyes = 0
total_faces = 0
total_eyes = 0
frame_count = 0
start_time = time.time()

# Colors
COLOR_FACE = (0, 255, 0)    # Green
COLOR_EYE = (255, 0, 0)     # Blue  
COLOR_TEXT = (0, 255, 255)  # Yellow
COLOR_STATS = (255, 255, 0) # Cyan

print("\n📊 Starting detection...")

while True:
    # Read frame from camera
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera error!")
        break
    
    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Reset current counters
    current_faces = len(faces)
    current_eyes = 0
    
    # Update total counters
    if current_faces > 0:
        total_faces += current_faces
    
    # Process each detected face
    for (x, y, w, h) in faces:
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), COLOR_FACE, 2)
        cv2.putText(frame, 'FACE', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FACE, 2)
        
        # Extract face region for eye detection
        face_roi = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_roi, 1.1, 3)
        
        # Count eyes in this face
        eyes_in_face = len(eyes)
        current_eyes += eyes_in_face
        total_eyes += eyes_in_face
        
        # Draw eye rectangles and count
        for i, (ex, ey, ew, eh) in enumerate(eyes):
            # Draw eye rectangle
            cv2.rectangle(frame, 
                         (x+ex, y+ey), 
                         (x+ex+ew, y+ey+eh), 
                         COLOR_EYE, 2)
            
            # Label each eye with number
            cv2.putText(frame, f'E{i+1}', 
                       (x+ex, y+ey-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_EYE, 1)
        
        # Display eye count for this face
        cv2.putText(frame, f'Eyes: {eyes_in_face}', 
                   (x, y+h+20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EYE, 1)
    
    # Calculate FPS
    frame_count += 1
    if frame_count >= 30:
        fps = frame_count / (time.time() - start_time)
        frame_count = 0
        start_time = time.time()
    
    # ===================== DISPLAY STATISTICS =====================
    y_offset = 30
    line_height = 25
    
    # Real-time counters (left side)
    cv2.putText(frame, '📊 REAL-TIME COUNTERS', (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
    
    cv2.putText(frame, f'👥 Faces: {current_faces}', (20, y_offset + line_height),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FACE, 1)
    
    cv2.putText(frame, f'👁️ Eyes: {current_eyes}', (20, y_offset + line_height*2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EYE, 1)
    
    # Total counters (right side)
    cv2.putText(frame, '📈 TOTAL COUNTERS', (350, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
    
    cv2.putText(frame, f'📋 Total Faces: {total_faces}', (360, y_offset + line_height),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_STATS, 1)
    
    cv2.putText(frame, f'📊 Total Eyes: {total_eyes}', (360, y_offset + line_height*2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_STATS, 1)
    
    # Display FPS
    cv2.putText(frame, f'⚡ FPS: {fps:.1f}', (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Display controls
    cv2.putText(frame, "🔄 'r'=Reset | 📸 's'=Screenshot | ❌ 'q'=Quit", 
                (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Show frame
    cv2.imshow('🎭 Face & Eye Detection with Counting', frame)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Quit
        break
    elif key == ord('s'):  # Save screenshot
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f'detection_{timestamp}.jpg'
        cv2.imwrite(filename, frame)
        print(f"📸 Screenshot saved as '{filename}'")
    elif key == ord('r'):  # Reset counters
        total_faces = 0
        total_eyes = 0
        print("🔄 Counters reset to zero!")

# Cleanup
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*50)
print("📊 FINAL STATISTICS:")
print(f"   Total Faces Detected: {total_faces}")
print(f"   Total Eyes Detected: {total_eyes}")
if total_faces > 0:
    avg_eyes_per_face = total_eyes / total_faces
    print(f"   Average Eyes per Face: {avg_eyes_per_face:.1f}")
print("="*50)
print("👋 Program ended successfully!")
🔍 How It Works
Eye Counting Algorithm:
Face Detection Phase:

Detect all faces in frame using Haar Cascade

Count current faces → current_faces

Eye Detection Phase:

For each detected face, search for eyes within that region

Count eyes in each face → eyes_in_face

Sum all eyes → current_eyes

Counter Management:

Current Counters: Reset each frame (real-time)

Total Counters: Accumulate across frames (session total)

Visual Display:

Separate sections for real-time vs total counts

Color-coded for easy differentiation

Individual eye numbering within each face

📊 Statistics Display
The application displays four key metrics:

Left Panel (Real-time):
text
👥 Faces: 2      ← Current faces in frame
👁️ Eyes: 4       ← Current eyes in frame
Right Panel (Session Total):
text
📋 Total Faces: 15   ← All faces detected since start
📊 Total Eyes: 30    ← All eyes detected since start
Additional Stats:
FPS: Frame rate for performance monitoring

Eyes per Face: Calculated average (shown at program end)

🎯 Enhanced Features
1. Individual Eye Numbering
Each eye within a face is labeled (E1, E2, E3, etc.) for clear identification.

2. Face-Specific Eye Count
Displays "Eyes: X" below each face showing how many eyes were found in that specific face.

3. Counter Reset
Press 'r' to reset total counters while keeping the application running.

4. Timestamped Screenshots
Screenshots are automatically named with timestamp: detection_20241215_143022.jpg

5. Final Statistics
When you quit, the program shows:

Total faces detected

Total eyes detected

Average eyes per face

🐛 Troubleshooting
Eye Counting Issues:
Problem	Solution
Eye count seems too high	Adjust minNeighbors in eye detection (increase to 5-7)
Eye count too low	Decrease scaleFactor to 1.05 for more sensitive detection
Eyes detected outside faces	Ensure face_roi is correctly extracting face region
Inconsistent counts	Add delay between frame processing for stability
Optimization Tips:
python
# For better eye counting, adjust these parameters:
eyes = eye_cascade.detectMultiScale(
    face_roi,
    scaleFactor=1.05,    # Smaller = more sensitive
    minNeighbors=4,      # Higher = fewer false positives
    minSize=(20, 20),    # Minimum eye size
    maxSize=(50, 50)     # Maximum eye size
)
📈 Future Enhancements
Eye Counting Improvements:
Blink Detection - Track eye opening/closing events

Eye State Classification - Open vs Closed eyes counter

Gaze Tracking - Count eye movements/directions

Pupil Detection - Count and track pupil positions

Statistical Features:
Time-based Analysis - Faces/Eyes per minute

Heatmap Overlay - Show detection density areas

Export Statistics - Save counts to CSV/Excel

Real-time Graphs - Visualize detection trends

🏆 What You've Learned
Technical Skills Enhanced:
Real-time object counting with OpenCV

Counter management in video streams

Multi-level detection (faces → eyes)

Statistical display and visualization

Performance optimization for counting algorithms

AI Concepts Demonstrated:
Cascaded detection and region of interest

Real-time data aggregation

Visual feedback systems

User interaction with AI outputs

🎮 Try These Experiments:
Multiple People Test: Have 2-3 people in frame and watch counters

Eye Coverage Test: Cover one eye and see counter adjust

Distance Test: Move closer/further and observe detection changes

Lighting Test: Change room lighting and see effect on detection

📊 Sample Output
text
📊 Starting detection...
📸 Screenshot saved as 'detection_20241215_143022.jpg'
🔄 Counters reset to zero!

==================================================
📊 FINAL STATISTICS:
   Total Faces Detected: 42
   Total Eyes Detected: 83
   Average Eyes per Face: 2.0
==================================================
👋 Program ended successfully!
🎯 Challenge: Can you modify the code to also count and display the maximum number of people detected at once during the session? Hint: You'll need to track the highest value of current_faces!




FPS: Frames Per Second
🎬 Basic Definition
FPS = Frames Per Second
It's the number of images (frames) your computer processes and displays every second.

📊 Simple Analogy:
Think of FPS like a flipbook:

Low FPS (5 FPS) = Flip slowly → Choppy, jerky motion (like a slideshow)

High FPS (60 FPS) = Flip quickly → Smooth, fluid motion (like a movie)

🎮 Real-World Examples:
FPS	What It Feels Like	Example
1-10 FPS	Very choppy, hard to watch	Old slideshow, laggy video call
15-24 FPS	Minimum for "motion"	Old movies, basic animation
30 FPS	Standard smoothness	TV shows, console games, YouTube videos
60 FPS	Very smooth	PC gaming, sports broadcasts
120+ FPS	Ultra-smooth	High-end gaming, slow-motion video
🔍 In Your Face Detection Project:
What Your Code Shows:
python
# Your code calculates FPS:
fps = frame_count / (time.time() - start_time)
# This means: "How many frames processed in the last second?"
Why FPS Matters for You:
Performance Indicator:

High FPS (30+) = Good! System working well

Low FPS (<15) = Problem! Might need optimization



📈 FPS Benchmarks for Computer Vision:
Application	Target FPS	Why?
Security Camera	15-30 FPS	Balance between smoothness and storage
Face Recognition	10-20 FPS	Processing takes time
Self-driving Car	30-60 FPS	Need quick decisions
Your Project	20-30 FPS	Good real-time experience# Face-and-eye-Decatetion
