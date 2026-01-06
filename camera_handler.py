"""
Camera handler for Raspberry Pi and USB cameras
Provides fallback options for different camera types
"""
import cv2
import os
import platform
import time

class CameraHandler:
    def __init__(self):
        self.camera_type = None
        self.cap = None
        self.is_raspberry_pi = self._detect_raspberry_pi()
        
    def _detect_raspberry_pi(self):
        """Detect if running on Raspberry Pi"""
        try:
            with open('/proc/cpuinfo', 'r') as f:
                cpuinfo = f.read()
                return 'Raspberry Pi' in cpuinfo or 'BCM' in cpuinfo
        except:
            return False
    
    def initialize_camera(self, preferred_camera=1):
        """Initialize camera with fallback options"""
        print(f"Initializing camera on {'Raspberry Pi' if self.is_raspberry_pi else 'Windows/Linux'}...")
        
        # Try different camera initialization methods
        if self.is_raspberry_pi:
            return self._init_raspberry_pi_camera(preferred_camera)
        else:
            return self._init_usb_camera(preferred_camera)
    
    def _init_raspberry_pi_camera(self, preferred_camera):
        """Initialize camera on Raspberry Pi with fallbacks"""
        cameras_to_try = [0, 1, 2, -1]  # Try different indices
        
        for camera_idx in cameras_to_try:
            try:
                print(f"Trying camera index {camera_idx}...")
                cap = cv2.VideoCapture(camera_idx)
                
                if cap.isOpened():
                    # Test if we can actually read a frame
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"Camera {camera_idx} initialized successfully!")
                        self.camera_type = "opencv_rpi"
                        self.cap = cap
                        
                        # Set camera properties for Raspberry Pi
                        self._set_camera_properties()
                        return True
                    else:
                        cap.release()
                else:
                    cap.release()
                    
            except Exception as e:
                print(f"Failed to initialize camera {camera_idx}: {e}")
                continue
        
        print("Failed to initialize any camera. Trying legacy USB mode...")
        return self._init_legacy_usb_camera()
    
    def _init_usb_camera(self, preferred_camera):
        """Initialize USB camera on Windows/Linux"""
        cameras_to_try = [preferred_camera, 0, 1, 2]
        
        for camera_idx in cameras_to_try:
            try:
                print(f"Trying USB camera index {camera_idx}...")
                cap = cv2.VideoCapture(camera_idx)
                
                if cap.isOpened():
                    # Test if we can actually read a frame
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"USB Camera {camera_idx} initialized successfully!")
                        self.camera_type = "usb"
                        self.cap = cap
                        
                        # Set camera properties
                        self._set_camera_properties()
                        return True
                    else:
                        cap.release()
                else:
                    cap.release()
                    
            except Exception as e:
                print(f"Failed to initialize USB camera {camera_idx}: {e}")
                continue
        
        print("Failed to initialize any USB camera.")
        return False
    
    def _init_legacy_usb_camera(self):
        """Last resort: try basic USB camera initialization"""
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                self.camera_type = "legacy_usb"
                self.cap = cap
                print("Legacy USB camera initialized!")
                return True
        except Exception as e:
            print(f"Legacy USB camera failed: {e}")
        
        return False
    
    def _set_camera_properties(self):
        """Set optimal camera properties"""
        if not self.cap:
            return
            
        try:
            # Set resolution (may not work on all cameras)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Set FPS (may not work on all cameras)
            self.cap.set(cv2.CAP_PROP_FPS, 30)  # Reduced for RPi compatibility
            
            # Additional settings for better quality
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            
            print("Camera properties set successfully")
            
        except Exception as e:
            print(f"Warning: Could not set all camera properties: {e}")
    
    def read_frame(self):
        """Read a frame from the camera"""
        if not self.cap or not self.cap.isOpened():
            return None, None
            
        try:
            ret, frame = self.cap.read()
            return ret, frame
        except Exception as e:
            print(f"Error reading frame: {e}")
            return None, None
    
    def release(self):
        """Release camera resources"""
        if self.cap:
            self.cap.release()
            print("Camera released")
    
    def is_opened(self):
        """Check if camera is opened"""
        return self.cap is not None and self.cap.isOpened()
    
    def get_camera_info(self):
        """Get camera information"""
        return {
            "type": self.camera_type,
            "is_raspberry_pi": self.is_raspberry_pi,
            "is_opened": self.is_opened()
        }
