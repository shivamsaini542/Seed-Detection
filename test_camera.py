#!/usr/bin/env python3
"""
Camera Test Script
Tests camera functionality and helps diagnose issues
"""

import cv2
import time
import numpy as np

def test_camera_indices(max_index=5):
    """Test different camera indices to find working cameras"""
    print("Testing camera indices...")
    
    for i in range(max_index + 1):
        print(f"\nTesting camera index {i}...")
        cap = cv2.VideoCapture(i)
        
        if cap.isOpened():
            print(f"Camera {i}: Opened successfully")
            
            # Try to read a frame
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"Camera {i}: Frame read successful")
                print(f"  Resolution: {frame.shape[1]}x{frame.shape[0]}")
                print(f"  Data type: {frame.dtype}")
                print(f"  Size: {frame.size} bytes")
                
                # Check if frame is valid
                if np.all(frame == 0):
                    print(f"Camera {i}: WARNING - Frame is all black")
                else:
                    print(f"Camera {i}: Frame contains valid data")
                    
                # Show the frame briefly
                cv2.imshow(f'Camera {i} Test', frame)
                cv2.waitKey(1000)  # Show for 1 second
                cv2.destroyWindow(f'Camera {i} Test')
                
                cap.release()
                return i  # Return first working camera
            else:
                print(f"Camera {i}: Failed to read frame")
                cap.release()
        else:
            print(f"Camera {i}: Failed to open")
    
    print("\nNo working camera found!")
    return None

def test_camera_properties(camera_index):
    """Test camera properties and settings"""
    print(f"\nTesting camera {camera_index} properties...")
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Failed to open camera")
        return
    
    # Get current properties
    props = {
        'Width': cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        'Height': cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
        'FPS': cap.get(cv2.CAP_PROP_FPS),
        'Brightness': cap.get(cv2.CAP_PROP_BRIGHTNESS),
        'Contrast': cap.get(cv2.CAP_PROP_CONTRAST),
        'Saturation': cap.get(cv2.CAP_PROP_SATURATION),
        'Auto Focus': cap.get(cv2.CAP_PROP_AUTOFOCUS),
        'Buffer Size': cap.get(cv2.CAP_PROP_BUFFERSIZE)
    }
    
    print("Current camera properties:")
    for prop, value in props.items():
        print(f"  {prop}: {value}")
    
    # Try to set common resolutions
    resolutions = [
        (640, 480),
        (1280, 720),
        (1920, 1080)
    ]
    
    print("\nTesting resolutions:")
    for width, height in resolutions:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        ret, frame = cap.read()
        if ret and frame is not None:
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  {width}x{height}: Actual {actual_width}x{actual_height} - OK")
        else:
            print(f"  {width}x{height}: Failed")
    
    cap.release()

def continuous_test(camera_index, duration=10):
    """Test continuous frame capture"""
    print(f"\nContinuous test for {duration} seconds...")
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Failed to open camera")
        return
    
    start_time = time.time()
    frame_count = 0
    error_count = 0
    
    while time.time() - start_time < duration:
        ret, frame = cap.read()
        frame_count += 1
        
        if not ret or frame is None:
            error_count += 1
            print(f"Frame {frame_count}: Error")
            time.sleep(0.1)
            continue
        
        # Show frame
        cv2.imshow('Continuous Test', frame)
        
        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    success_rate = ((frame_count - error_count) / frame_count) * 100
    print(f"\nTest complete:")
    print(f"  Total frames: {frame_count}")
    print(f"  Errors: {error_count}")
    print(f"  Success rate: {success_rate:.1f}%")

def main():
    print("=== Camera Test Script ===")
    print("This script will test your camera setup and help diagnose issues.\n")
    
    # Test different camera indices
    working_camera = test_camera_indices(5)
    
    if working_camera is None:
        print("\n=== TROUBLESHOOTING TIPS ===")
        print("1. Make sure camera is properly connected")
        print("2. Check if another application is using the camera")
        print("3. Try unplugging and reconnecting the camera")
        print("4. Check camera drivers and permissions")
        print("5. Try a different USB port")
        return
    
    print(f"\n=== Found working camera: index {working_camera} ===")
    
    # Test camera properties
    test_camera_properties(working_camera)
    
    # Ask user if they want to run continuous test
    print("\nDo you want to run a continuous test? (y/n)")
    response = input().strip().lower()
    
    if response == 'y':
        continuous_test(working_camera)
    
    print("\n=== Test Complete ===")
    print(f"Recommended camera index: {working_camera}")
    print("You can use this index in the detection system.")

if __name__ == "__main__":
    main()
