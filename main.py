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
# Wrap resolution setting in try-except to avoid errors
try:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✅ Resolution set to 640x480")
except Exception:
    print("⚠️ Using default camera resolution")

# Counters
current_faces = 0
current_eyes = 0
total_faces = 0
total_eyes = 0
frame_count = 0
start_time = time.time()
fps = 0  # Initialize fps variable

# Colors - FIXED: Changed COLOR_EYE from (0, 0, 225) to (0, 0, 255)
COLOR_FACE = (0, 255, 0)    # Green
COLOR_EYE = (0, 0, 255)     # Red (FIXED: was 225, should be 255)
COLOR_TEXT = (0, 255, 255)  # Yellow
COLOR_STATS = (255, 255, 0)  # Cyan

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
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=6)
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
    # Calculate FPS (fixed - define fps before using it)
    frame_count += 1
    if frame_count >= 30:
        fps = frame_count / (time.time() - start_time)
        frame_count = 0
        start_time = time.time()
    # If less than 30 frames, keep previous fps value    
    # ===================== DISPLAY STATISTICS =====================
    y_offset = 30
    line_height = 25
    # Real-time counters (left side)
    cv2.putText(frame, 'REAL-TIME COUNTERS', (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)    
    cv2.putText(frame, f'Faces: {current_faces}', (20, y_offset + line_height),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FACE, 1)    
    cv2.putText(frame, f'Eyes: {current_eyes}', (20, y_offset + line_height*2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EYE, 1)    
    # Total counters (right side) - ADDED BACK
    cv2.putText(frame, 'TOTAL COUNTERS', (350, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)    
    cv2.putText(frame, f'Total Faces: {total_faces}',
                (360, y_offset + line_height),               
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_STATS, 1)    
    cv2.putText(frame, f'Total Eyes: {total_eyes}',
                (360, y_offset + line_height*2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_STATS, 1)    
    # Display FPS (now fps is always defined)
    cv2.putText(frame, f'FPS: {fps:.1f}', (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)    
    # Display controls - FIXED THIS LINE (removed "py")
    cv2.putText(frame, "r=Reset | s=Screenshot | q=Quit", 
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

print("👋 Program ended successfully!")
print("======================================")