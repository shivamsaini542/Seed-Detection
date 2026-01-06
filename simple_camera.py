"""
Simple Camera Fallback Handler
Basic camera initialization to avoid backend issues
"""
import cv2
import time

class SimpleCameraHandler:
    """Simple camera handler for problematic camera setups"""
    
    def __init__(self):
        self.cap = None
        self.camera_index = None
        self.backend = None
        
    def initialize(self):
        """Initialize camera with basic settings"""
        print("Initializing simple camera handler...")
        
        # Try different camera indices and backends
        configurations = [
            (0, cv2.CAP_DSHOW),     # DirectShow
            (0, cv2.CAP_MSMF),      # Media Foundation  
            (0, cv2.CAP_ANY),       # Auto-detect
            (1, cv2.CAP_DSHOW),     # Try index 1 with DirectShow
            (1, cv2.CAP_MSMF),      # Try index 1 with Media Foundation
            (1, cv2.CAP_ANY),       # Try index 1 with auto-detect
        ]
        
        for idx, backend in configurations:
            try:
                print(f"Trying camera {idx} with backend {backend}...")
                cap = cv2.VideoCapture(idx + backend)
                
                if cap.isOpened():
                    # Set basic properties before testing
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 15)
                    
                    # Test frame reading
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        self.cap = cap
                        self.camera_index = idx
                        self.backend = backend
                        
                        backend_names = {
                            cv2.CAP_DSHOW: "DirectShow",
                            cv2.CAP_MSMF: "Media Foundation",
                            cv2.CAP_ANY: "Auto-detect"
                        }
                        
                        print(f"Camera initialized: Index {idx}, Backend {backend_names.get(backend, 'Unknown')}")
                        return True
                    else:
                        cap.release()
                else:
                    cap.release()
                    
            except Exception as e:
                print(f"Configuration failed: {e}")
                continue
        
        print("Failed to initialize camera with simple handler")
        return False
    
    def read_frame(self):
        """Read a frame with basic error handling"""
        if not self.cap or not self.cap.isOpened():
            return False, None
            
        try:
            ret, frame = self.cap.read()
            
            if ret and frame is not None:
                # Basic validation
                if frame.size > 0 and frame.shape[0] > 0 and frame.shape[1] > 0:
                    return True, frame
                    
            return False, None
            
        except Exception as e:
            print(f"Frame read error: {e}")
            return False, None
    
    def release(self):
        """Release camera"""
        if self.cap:
            self.cap.release()
            print("Simple camera released")

def test_simple_camera():
    """Test the simple camera handler"""
    print("=== Testing Simple Camera Handler ===")
    
    camera = SimpleCameraHandler()
    
    if not camera.initialize():
        print("Camera initialization failed")
        return False
    
    print("Testing frame capture...")
    
    success_count = 0
    total_tests = 10
    
    for i in range(total_tests):
        ret, frame = camera.read_frame()
        if ret and frame is not None:
            success_count += 1
            print(f"Frame {i+1}: SUCCESS ({frame.shape})")
        else:
            print(f"Frame {i+1}: FAILED")
        time.sleep(0.1)
    
    camera.release()
    
    success_rate = (success_count / total_tests) * 100
    print(f"\nResults: {success_count}/{total_tests} frames ({success_rate:.1f}% success rate)")
    
    return success_rate >= 80  # Consider successful if 80%+ frames work

if __name__ == "__main__":
    test_simple_camera()
