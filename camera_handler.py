"""
Camera handler for Raspberry Pi and USB cameras
Provides fallback options for different camera types
"""
import cv2
import os
import platform
import time
import numpy as np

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
            success = self._init_raspberry_pi_camera(preferred_camera)
        else:
            success = self._init_usb_camera(preferred_camera)
        
        # If advanced initialization fails, try simple fallback
        if not success:
            print("Advanced camera initialization failed. Trying simple fallback...")
            try:
                from simple_camera import SimpleCameraHandler
                simple_handler = SimpleCameraHandler()
                if simple_handler.initialize():
                    # Copy the simple handler's camera to this handler
                    self.cap = simple_handler.cap
                    self.camera_type = "simple_fallback"
                    print("Simple camera fallback successful!")
                    return True
            except ImportError:
                print("Simple camera handler not available")
            except Exception as e:
                print(f"Simple camera fallback failed: {e}")
        
        return success
    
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
        """Initialize USB camera on Windows/Linux with multiple backend support"""
        cameras_to_try = [preferred_camera, 0, 1, 2]
        
        for camera_idx in cameras_to_try:
            try:
                print(f"Trying USB camera index {camera_idx}...")
                
                # Try different backends for Windows
                backends_to_try = [
                    cv2.CAP_DSHOW,      # DirectShow (Windows)
                    cv2.CAP_MSMF,       # Media Foundation (Windows)
                    cv2.CAP_ANY,        # Auto-detect
                ]
                
                for backend in backends_to_try:
                    try:
                        cap = cv2.VideoCapture(camera_idx + backend)
                        
                        if cap.isOpened():
                            # Test if we can actually read a frame
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                backend_name = {
                                    cv2.CAP_DSHOW: "DirectShow",
                                    cv2.CAP_MSMF: "Media Foundation", 
                                    cv2.CAP_ANY: "Auto-detect"
                                }.get(backend, "Unknown")
                                
                                print(f"USB Camera {camera_idx} initialized successfully with {backend_name}!")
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
                        print(f"Backend failed for camera {camera_idx}: {e}")
                        continue
                        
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
        """Set optimal camera properties with error handling"""
        if not self.cap:
            return
            
        try:
            # Test read a frame first to ensure camera is working
            test_ret, test_frame = self.cap.read()
            if not test_ret or test_frame is None:
                print("Warning: Camera test read failed, skipping property settings")
                return
                
            # Set resolution (may not work on all cameras)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Set FPS (may not work on all cameras)
            self.cap.set(cv2.CAP_PROP_FPS, 30)  # Reduced for RPi compatibility
            
            # Additional settings for better quality
            try:
                self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            except:
                pass  # Auto-focus may not be available on all cameras
                
            # Set buffer size to reduce latency
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except:
                pass
                
            print("Camera properties set successfully")
            
        except Exception as e:
            print(f"Warning: Could not set all camera properties: {e}")
            print("Camera will work with default settings")
    
    def read_frame(self):
        """Read a frame from the camera with enhanced error handling for different backends"""
        if not self.cap or not self.cap.isOpened():
            return None, None
            
        try:
            ret, frame = self.cap.read()
            
            # Validate frame quality
            if not ret or frame is None:
                return None, None
                
            # Check frame dimensions and data
            if frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
                return None, None
                
            # Check if frame is corrupted (all zeros or invalid)
            if np.all(frame == 0):
                return None, None
                
            # Validate frame data type and shape
            if len(frame.shape) != 3 or frame.shape[2] not in [3, 4]:
                return None, None
                
            return True, frame
            
        except Exception as e:
            error_msg = str(e)
            print(f"Camera frame error: {e}")
            
            # Handle specific backend errors
            if "Assertion failed" in error_msg and "step >= minstep" in error_msg:
                print("Detected OpenCV backend issue. Attempting recovery...")
                try:
                    # Try to reset the camera with different settings
                    self.cap.release()
                    time.sleep(0.5)
                    
                    # Try with DirectShow backend (more stable on Windows)
                    if hasattr(cv2, 'CAP_DSHOW'):
                        self.cap = cv2.VideoCapture(0 + cv2.CAP_DSHOW)
                        if self.cap.isOpened():
                            # Set minimal properties to avoid issues
                            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                            self.cap.set(cv2.CAP_PROP_FPS, 15)
                            print("Camera reinitialized with DirectShow backend")
                            return None, None
                except Exception as reinit_error:
                    print(f"Reinitialization failed: {reinit_error}")
            
            # For other serious errors, try full reinitialization
            elif "Assertion failed" in error_msg:
                print("Attempting camera reinitialization...")
                try:
                    self.cap.release()
                    time.sleep(0.5)
                    # Try to reinitialize with same settings
                    if self.is_raspberry_pi:
                        self._init_raspberry_pi_camera(0)
                    else:
                        self._init_usb_camera(0)
                except:
                    pass
                    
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
