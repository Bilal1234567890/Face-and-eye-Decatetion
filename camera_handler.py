"""
Real-time Camera Processing Module
Handles video capture and frame processing
"""

import cv2
import numpy as np
from collections import deque
import time


class CameraHandler:
    """Manage camera input and video capture"""    
    def __init__(self, camera_id=0, width=640, height=480, fps=30):
        """
        Initialize camera handler
        Args:
            camera_id (int): Camera device ID (0 for default)
            width (int): Frame width
            height (int): Frame height
            fps (int): Target frames per second
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.target_fps = fps
        self.cap = None
        self.is_open = False                                                            

    def open_camera(self):
        """Open camera device"""
        self.cap = cv2.VideoCapture(self.camera_id)        
        if not self.cap.isOpened():
            print(f"Error: Cannot open camera {self.camera_id}")
            return False        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # Reduce buffer for less latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        
        self.is_open = True
        print(f"Camera {self.camera_id} opened successfully")
        return True

    def read_frame(self):
        """
        Read a frame from camera        
        Returns:
            tuple: (success, frame)
        """
        if not self.is_open:
            return False, None        
        success, frame = self.cap.read()        
        if success and frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))        
        return success, frame

    def close_camera(self):
        """Close camera device"""
        if self.cap is not None:
            self.cap.release()
        self.is_open = False
        print("Camera closed")

    def __del__(self):
        """Cleanup on deletion"""
        self.close_camera()


class FrameProcessor:
    """Process and display frames with detections"""    
    def __init__(self, width=640, height=480):
        """
        Initialize frame processor        
        Args:
            width (int): Frame width
            height (int): Frame height
        """
        self.width = width
        self.height = height
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()    
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml')

    def draw_face_boxes(self, frame, faces):
        """
        Draw bounding boxes around detected faces        
        Args:
            frame (np.ndarray): Input frame
            faces (list): List of face bounding boxes            
        Returns:
            np.ndarray: Frame with drawn boxes
        """
        output = frame.copy()
        
        for i, (x, y, w, h) in enumerate(faces):
            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"Face {i+1}"
            cv2.putText(output, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output
    
    def draw_eye_boxes(self, frame, eyes):
        """
        Draw bounding boxes around detected eyes
        
        Args:
            frame (np.ndarray): Input frame
            eyes (list): List of eye bounding boxes
            
        Returns:
            np.ndarray: Frame with drawn boxes
        """
        output = frame.copy()
        
        for i, (x, y, w, h) in enumerate(eyes):
            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Draw circle at center
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(output, (cx, cy), 3, (255, 0, 0), -1)
        
        return output
    
    def draw_pupil(self, frame, eye_region, pupil_pos, eye_bbox):
        """
        Draw pupil detection
        
        Args:
            frame (np.ndarray): Input frame
            eye_region (np.ndarray): Eye ROI
            pupil_pos (tuple): Pupil position (x, y, radius)
            eye_bbox (tuple): Eye bounding box (x, y, w, h)
            
        Returns:
            np.ndarray: Frame with drawn pupil
        """
        output = frame.copy()
        
        if pupil_pos is None:
            return output
        
        ex, ey, ew, eh = eye_bbox
        px, py, pr = pupil_pos
        
        # Convert pupil position to frame coordinates
        frame_px = ex + px
        frame_py = ey + py
        
        # Draw circle
        cv2.circle(output, (frame_px, frame_py), pr + 2, (0, 165, 255), 2)
        cv2.circle(output, (frame_px, frame_py), 2, (0, 165, 255), -1)
        
        return output
    
    def draw_stats(self, frame, stats_dict):
        """
        Draw statistics on frame
        
        Args:
            frame (np.ndarray): Input frame
            stats_dict (dict): Statistics to display
            
        Returns:
            np.ndarray: Frame with drawn stats
        """
        output = frame.copy()
        y_offset = 30
        
        for key, value in stats_dict.items():
            text = f"{key}: {value}"
            cv2.putText(output, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 30
        
        return output
    
    def update_fps(self):
        """Update FPS counter"""
        current_time = time.time()
        frame_time = current_time - self.last_time
        
        if frame_time > 0:
            current_fps = 1.0 / frame_time
            self.fps_history.append(current_fps)
        
        self.last_time = current_time
    
    def get_avg_fps(self):
        """Get average FPS"""
        if not self.fps_history:
            return 0
        return np.mean(self.fps_history)
    
    def resize_frame(self, frame, scale=1.0):
        """
        Resize frame by scale factor
        
        Args:
            frame (np.ndarray): Input frame
            scale (float): Scale factor
            
        Returns:
            np.ndarray: Resized frame
        """
        if scale == 1.0:
            return frame
        
        new_width = int(frame.shape[1] * scale)
        new_height = int(frame.shape[0] * scale)
        
        return cv2.resize(frame, (new_width, new_height))
    
    def apply_filters(self, frame, filter_type='none'):
        """
        Apply visual filters to frame
        
        Args:
            frame (np.ndarray): Input frame
            filter_type (str): Filter type
                ('none', 'gray', 'blur', 'edge', 'hsv')
            
        Returns:
            np.ndarray: Filtered frame
        """
        if filter_type == 'gray':
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif filter_type == 'blur':
            return cv2.GaussianBlur(frame, (11, 11), 0)
        elif filter_type == 'edge':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        elif filter_type == 'hsv':
            return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        else:
            return frame