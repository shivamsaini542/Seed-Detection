import cv2
import numpy as np
import tensorflow as tf
import time
import os
from datetime import datetime
from camera_handler import CameraHandler

class ImprovedSeedDetector:
    def __init__(self):
        # Load models
        try:
            self.best_model = tf.keras.models.load_model('trainedModels/best_seed_model_improved.keras')
            print("Best model loaded successfully!")
        except Exception as e:
            print(f"Error loading best model: {e}")
            return
        
        try:
            self.final_model = tf.keras.models.load_model('trainedModels/final_seed_model_improved.keras')
            print("Final model loaded successfully!")
        except Exception as e:
            print(f"Error loading final model: {e}")
            return
        
        # Seed classes
        self.class_names = [
            "Ageratum conyzoidis",
            "Amaranthus spinosus", 
            "Echinochloa colona",
            "Echinochloa crus-galli",
            "Parthenium hysterophorus"
        ]
        
        # Detection thresholds - more strict for better no-seed detection
        self.NO_DETECTION_THRESHOLD = 0.25   # Increased from 0.15 (25% confidence needed)
        self.LOW_THRESHOLD = 0.35            # 25-50%
        self.MID_THRESHOLD = 0.65            # 50-80%
        # > 80% = HIGH
        
        self.STABLE_FRAMES = 5  # Need 5 consistent frames for detection
        
        # Tracking
        self.detection_history = []
        self.last_saved_class = None
        self.last_saved_level = None
        self.stable_detection_count = 0
        self.current_stable_class = None
        self.current_stable_level = None
        
        # Statistics
        self.detection_counts = {
            "NO DETECTION": 0,
            "LOW DETECTION": 0,
            "MID DETECTION": 0,
            "HIGH DETECTION": 0
        }
        self.saved_counts = {
            "LOW DETECTION": 0,
            "MID DETECTION": 0,
            "HIGH DETECTION": 0
        }
        
        # Create output directory
        self.output_dir = "detected_seeds"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Created output directory: {self.output_dir}")
        
        print(f"Loaded {len(self.class_names)} seed classes")
        print("\nDetection Levels:")
        print("  NO DETECTION: < 25%")
        print("  LOW DETECTION: 25-50%")
        print("  MID DETECTION: 50-80%")
        print("  HIGH DETECTION: > 80%")
    
    def get_detection_level(self, confidence):
        """Get detection level based on confidence percentages"""
        confidence_percent = confidence * 100
        
        if confidence_percent < 25:
            return "NO DETECTION", (128, 128, 128), 1  # Gray
        elif 25 <= confidence_percent < 50:
            return "LOW DETECTION", (0, 0, 255), 2     # Red
        elif 50 <= confidence_percent < 80:
            return "MID DETECTION", (0, 165, 255), 3   # Orange
        else:
            return "HIGH DETECTION", (0, 255, 0), 4    # Green
    
    def preprocess_frame(self, frame):
        """Preprocess frame for model prediction"""
        resized = cv2.resize(frame, (128, 128))
        normalized = resized / 255.0
        processed = np.expand_dims(normalized, axis=0)
        return processed

    def extract_roi_from_contours(self, frame, contours, padding=15):
        """
        Extract ROI around the largest contour with padding
        """
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)

        # Add padding safely
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(frame.shape[1] - x, w + 2 * padding)
        h = min(frame.shape[0] - y, h + 2 * padding)

        # Validate ROI size
        if w <= 0 or h <= 0:
            return None

        roi = frame[y:y+h, x:x+w]
        return roi

    def no_detection_result(self):
        return {
            'class': 'No Detection',
            'confidence': 0.0,
            'class_idx': -1,
            'all_predictions': None,
            'confidence_percent': 0.0
        }

    def predict_with_ensemble(self, frame, contours):
        """ROI-based ensemble prediction with strong no-detection handling"""

        # ---- HARD NO-DETECTION GATES ----
        MIN_SEED_AREA = 1200  # Increased from 800
        if not contours or max(cv2.contourArea(c) for c in contours) < MIN_SEED_AREA:
            return self.no_detection_result()

        frame_area = frame.shape[0] * frame.shape[1]
        total_area = sum(cv2.contourArea(c) for c in contours)

        # Reject tiny background noise (iron net holes) - stricter threshold
        if total_area < frame_area * 0.005:  # Increased from 0.003
            return self.no_detection_result()

        # Require minimum number of seed-like regions
        if len(contours) < 2:  # Need at least 2 potential seed regions
            return self.no_detection_result()

        # Extract ROI
        roi = self.extract_roi_from_contours(frame, contours)
        if roi is None or roi.size == 0:
            return self.no_detection_result()

        # Resize ROI for CNN
        roi_resized = cv2.resize(roi, (128, 128))

        # Preprocess ROI
        processed_frame = self.preprocess_frame(roi_resized)

        # ---- MODEL PREDICTIONS ----
        pred_best = self.best_model.predict(processed_frame, verbose=0)[0]
        pred_final = self.final_model.predict(processed_frame, verbose=0)[0]

        predictions = (pred_best + pred_final) / 2
        top_confidence = float(np.max(predictions))
        top_class_idx = int(np.argmax(predictions))

        # Final confidence gate - more strict
        if top_confidence < self.NO_DETECTION_THRESHOLD:
            return self.no_detection_result()

        # Additional validation: check if top prediction is significantly better than others
        sorted_predictions = np.sort(predictions)[::-1]
        if len(sorted_predictions) >= 2:
            confidence_gap = sorted_predictions[0] - sorted_predictions[1]
            # Require significant confidence gap (at least 20% difference)
            if confidence_gap < 0.2:
                return self.no_detection_result()

        return {
            'class': self.class_names[top_class_idx],
            'confidence': top_confidence,
            'class_idx': top_class_idx,
            'all_predictions': predictions,
            'confidence_percent': top_confidence * 100
        }

    def detect_seeds_in_frame(self, frame):
        """Detect potential seed regions using image processing"""
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for seed-like colors (much more restrictive)
        # Dark brown to black seeds
        lower1 = np.array([0, 50, 20])      # Very dark browns/blacks
        upper1 = np.array([20, 150, 80])     # Dark brown range
        
        # Medium brown seeds
        lower2 = np.array([8, 60, 30])       # Medium browns
        upper2 = np.array([25, 180, 120])    # Brown range
        
        # Green seeds (more restrictive)
        lower3 = np.array([40, 40, 30])       # Dark greens
        upper3 = np.array([75, 120, 80])     # Medium greens only
        
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask3 = cv2.inRange(hsv, lower3, upper3)
        
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.bitwise_or(mask, mask3)
        
        # Clean up mask more aggressively
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((5, 5), np.uint8)
        
        # Remove small noise first
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        # Then close larger gaps
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
        # Final cleanup
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = frame.shape[0] * frame.shape[1]
        
        # Much stricter size filtering for office environment
        min_area = frame_area * 0.002    # Increased from 0.001
        max_area = frame_area * 0.015     # Decreased from 0.02
        
        # Additional shape filtering for seed-like objects
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                # Check aspect ratio (seeds are typically somewhat rounded)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h
                
                # Seeds typically have aspect ratios between 0.5 and 2.0
                if 0.5 <= aspect_ratio <= 2.0:
                    # Check solidity (seeds are typically solid objects)
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    solidity = float(area) / hull_area if hull_area > 0 else 0
                    
                    # Seeds typically have high solidity (> 0.7)
                    if solidity > 0.7:
                        valid_contours.append(contour)
        
        return valid_contours
    
    def check_stable_detection(self, prediction):
        """Check if detection is stable across multiple frames"""
        if prediction['confidence'] < self.NO_DETECTION_THRESHOLD:
            # Reset for no detection
            self.stable_detection_count = 0
            self.current_stable_class = None
            self.current_stable_level = None
            return False
        
        current_class = prediction['class']
        current_confidence = prediction['confidence']
        current_level, _, _ = self.get_detection_level(current_confidence)
        
        # Check if same class and level as current stable detection
        if (self.current_stable_class == current_class and 
            self.current_stable_level == current_level):
            self.stable_detection_count += 1
        else:
            # New detection, reset counter
            self.stable_detection_count = 1
            self.current_stable_class = current_class
            self.current_stable_level = current_level
        
        # Check if we have enough stable frames
        if self.stable_detection_count >= self.STABLE_FRAMES:
            return True
        
        return False
    
    def save_detection(self, frame, prediction, contours, level_text):
        """Save detection with timestamp and metadata"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create filename with class, level, and timestamp
        safe_class = prediction['class'].replace(' ', '_').replace('.', '')
        filename = f"{safe_class}_{level_text}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        
        # Save the frame
        cv2.imwrite(filepath, frame)
        
        # Update saved counts
        self.saved_counts[level_text] += 1
        
        # Update last saved info
        self.last_saved_class = prediction['class']
        self.last_saved_level = level_text
        
        return filename
    
    def draw_detection_overlay(self, frame, prediction, contours, is_stable):
        """Draw detection overlay on frame"""
        height, width = frame.shape[:2]
        
        # Handle no detection case
        if prediction['confidence'] < self.NO_DETECTION_THRESHOLD:
            # Add instructions
            help_text = "Show a seed to detect or press 'Q' to quit"
            help_size = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
            help_x = (width - help_size[0]) // 2
            text_y = height // 2
            cv2.putText(frame, help_text, (help_x, text_y + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            return frame
        
        # Get detection level
        level_text, level_color, border_thickness = self.get_detection_level(prediction['confidence'])
        
        # Update statistics
        self.detection_counts[level_text] += 1
        
        # Draw all detected contours
        if contours:
            cv2.drawContours(frame, contours, -1, (255, 0, 255), 1)
            
            # Highlight largest contour with bounding box
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # Use level color for box
                cv2.rectangle(frame, (x, y), (x+w, y+h), level_color, border_thickness)
                
                # Draw detection point at center
                cx, cy = x + w//2, y + h//2
                cv2.circle(frame, (cx, cy), 5, level_color, -1)
                
                # Draw level badge near bounding box
                badge_text = level_text
                badge_size = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                badge_x = x
                badge_y = y - 10
                
                # Badge background
                cv2.rectangle(frame, (badge_x, badge_y - badge_size[1] - 5), 
                            (badge_x + badge_size[0] + 10, badge_y + 5), level_color, -1)
                cv2.putText(frame, badge_text, (badge_x + 5, badge_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Detection status panel
        panel_height = 180
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Display detection level prominently
        level_size = cv2.getTextSize(level_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)[0]
        level_x = (width - level_size[0]) // 2
        cv2.putText(frame, level_text, (level_x, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, level_color, 3)
        
        # Stability indicator
        if level_text != "NO DETECTION":
            if is_stable:
                status_text = "STABLE & READY TO SAVE"
                status_color = (0, 255, 255)
            else:
                status_text = f"STABILIZING... ({self.stable_detection_count}/{self.STABLE_FRAMES})"
                status_color = (255, 255, 0)
            
            status_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            status_x = (width - status_size[0]) // 2
            cv2.putText(frame, status_text, (status_x, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Seed information
        if prediction['confidence'] >= self.NO_DETECTION_THRESHOLD:
            seed_text = f"{prediction['class']} - {prediction['confidence_percent']:.1f}%"
            seed_size = cv2.getTextSize(seed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            seed_x = (width - seed_size[0]) // 2
            cv2.putText(frame, seed_text, (seed_x, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw confidence bar with threshold markers
        bar_width = 500
        bar_height = 25
        bar_x = (width - bar_width) // 2
        bar_y = 130
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (255, 255, 255), 2)
        
        # Fill bar
        fill_width = int(prediction['confidence'] * bar_width)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), 
                     level_color, -1)
        
        # Draw threshold markers and labels
        marker_y = bar_y + bar_height + 5
        thresholds = [
            (25, "LOW", (0, 0, 255)),
            (50, "MID", (0, 165, 255)),
            (80, "HIGH", (0, 255, 0))
        ]
        
        for threshold, label, marker_color in thresholds:
            marker_x = bar_x + int((threshold / 100) * bar_width)
            cv2.line(frame, (marker_x, bar_y), (marker_x, marker_y), marker_color, 2)
            cv2.putText(frame, f"{threshold}%", (marker_x - 15, marker_y + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, marker_color, 1)
        
        # Draw statistics sidebar
        self.draw_sidebar(frame, prediction, contours)
        
        return frame
    
    def draw_sidebar(self, frame, prediction, contours):
        """Draw statistics sidebar"""
        height, width = frame.shape[:2]
        sidebar_width = 350
        
        # Sidebar background
        overlay = frame.copy()
        cv2.rectangle(overlay, (width - sidebar_width, 0), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        y = 30
        x = width - sidebar_width + 10
        
        # Title
        cv2.putText(frame, "DETECTION STATISTICS", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 40
        
        # Detection level distribution
        cv2.putText(frame, "Detection Distribution:", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        total_detections = sum(self.detection_counts.values())
        for level, count in self.detection_counts.items():
            percentage = (count / total_detections * 100) if total_detections > 0 else 0
            level_colors = {
                "NO DETECTION": (128, 128, 128),
                "LOW DETECTION": (0, 0, 255),
                "MID DETECTION": (0, 165, 255),
                "HIGH DETECTION": (0, 255, 0)
            }
            color = level_colors[level]
            
            text = f"{level}: {percentage:.1f}%"
            cv2.putText(frame, text, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y += 20
        
        y += 20
        
        # Saved counts
        cv2.putText(frame, "Auto-Saved:", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        for level, count in self.saved_counts.items():
            if level == "NO DETECTION":
                continue
            level_colors = {
                "LOW DETECTION": (0, 0, 255),
                "MID DETECTION": (0, 165, 255),
                "HIGH DETECTION": (0, 255, 0)
            }
            color = level_colors[level]
            
            text = f"{level}: {count}"
            cv2.putText(frame, text, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y += 20
        
        y += 20
        
        # Number of potential seeds
        cv2.putText(frame, f"Seed Regions: {len(contours)}", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 30
        
        # All class predictions
        cv2.putText(frame, "All Predictions:", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Sort predictions
        sorted_indices = np.argsort(prediction['all_predictions'])[::1]
        
        for i, idx in enumerate(sorted_indices[:5]):
            class_name = self.class_names[idx]
            confidence = prediction['all_predictions'][idx] * 100
            
            # Truncate long names
            if len(class_name) > 22:
                class_name = class_name[:19] + "..."
            
            color = (0, 255, 0) if i == 0 else (180, 180, 180)
            text = f"{i+1}. {class_name}: {confidence:.1f}%"
            cv2.putText(frame, text, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y += 20
        
        # Instructions
        y = height - 80
        cv2.putText(frame, "CONTROLS:", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 20
        cv2.putText(frame, "Q - Quit", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y += 18
        cv2.putText(frame, "S - Manual Save", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y += 18
        cv2.putText(frame, "R - Reset Detection", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def run_detection(self):
        """Main detection loop"""
        # Initialize camera with Raspberry Pi compatibility
        camera_handler = CameraHandler()
        
        if not camera_handler.initialize_camera(preferred_camera=1):
            print("Error: Could not initialize any camera")
            print("Please check:")
            print("1. Camera is properly connected")
            print("2. Camera permissions are set correctly")
            print("3. No other application is using the camera")
            return
        
        # Display camera information
        camera_info = camera_handler.get_camera_info()
        print(f"Camera Type: {camera_info['type']}")
        print(f"Raspberry Pi: {camera_info['is_raspberry_pi']}")
        print(f"Camera Opened: {camera_info['is_opened']}")
        
        print("\nCamera initialized successfully!")
        print("\nDETECTION SYSTEM READY")
        print("=" * 50)
        print("Place seed in view for detection")
        print("System will auto-save when detection is stable")
        print("\nDetection Levels:")
        print("  NO DETECTION: < 25% (Gray)")
        print("  LOW DETECTION: 25-50% (Red)")
        print("  MID DETECTION: 50-80% (Orange)")
        print("  HIGH DETECTION: > 80% (Green)")
        print("\nControls:")
        print("  Q - Quit")
        print("  S - Manual save current frame")
        print("  R - Reset detection tracking")
        print("=" * 50)
        
        frame_count = 0
        
        try:
            consecutive_errors = 0
            max_consecutive_errors = 10
            
            while True:
                ret, raw_frame = camera_handler.read_frame()
                
                if not ret or raw_frame is None:
                    consecutive_errors += 1
                    print(f"Warning: Could not read frame from camera (Error {consecutive_errors}/{max_consecutive_errors})")
                    
                    if consecutive_errors >= max_consecutive_errors:
                        print("Too many consecutive camera errors. Attempting camera reinitialization...")
                        try:
                            camera_handler.release()
                            time.sleep(1)
                            if not camera_handler.initialize_camera(preferred_camera=1):
                                print("Failed to reinitialize camera. Exiting...")
                                break
                            consecutive_errors = 0
                        except Exception as e:
                            print(f"Camera reinitialization failed: {e}")
                            break
                    
                    time.sleep(0.1)
                    continue

                # Reset error counter on successful frame read
                consecutive_errors = 0
                
                frame = raw_frame.copy()  # display frame
                
                frame_count += 1
                
                # Process every frame for smooth display
                contours = self.detect_seeds_in_frame(raw_frame)
                prediction = self.predict_with_ensemble(raw_frame, contours)
                
                # Get detection level
                level_text, level_color, _ = self.get_detection_level(prediction['confidence'])
                
                # Check for stable detection
                is_stable = self.check_stable_detection(prediction)
                
                # Auto-save on stable detection (except NO DETECTION)
                if is_stable and level_text != "NO DETECTION":
                    saved_file = self.save_detection(frame, prediction, contours, level_text)
                    if saved_file:
                        print(f"AUTO-SAVED [{level_text}]: {saved_file}")
                        print(f"  Seed: {prediction['class']}")
                        print(f"  Confidence: {prediction['confidence_percent']:.1f}%")
                        print(f"  Total saved: {sum(self.saved_counts.values())}")
                        print("-" * 50)
                
                # Draw overlay
                frame = self.draw_detection_overlay(frame, prediction, contours, is_stable)
                if frame is None or frame.size == 0:
                    continue
                
                # Show frame
                cv2.imshow('Seed Detection System - Detection Levels', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('s') or key == ord('S'):
                    # Manual save
                    if level_text != "NO DETECTION":
                        saved_file = self.save_detection(raw_frame, prediction, contours, level_text)
                        if saved_file:
                            print(f"MANUAL SAVE [{level_text}]: {saved_file}")
                elif key == ord('r') or key == ord('R'):
                    # Reset tracking
                    self.stable_detection_count = 0
                    self.current_stable_class = None
                    self.current_stable_level = None
                    self.last_saved_class = None
                    self.last_saved_level = None
                    print("Detection tracking reset")
        
        finally:
            # Cleanup
            camera_handler.release()
            cv2.destroyAllWindows()
        
        print("\n" + "=" * 50)
        print("DETECTION SESSION COMPLETE")
        print("=" * 50)
        print(f"Total frames processed: {frame_count}")
        print("\nDetection Distribution:")
        total = sum(self.detection_counts.values())
        for level, count in self.detection_counts.items():
            percentage = (count / total * 100) if total > 0 else 0
            print(f"  {level}: {count} ({percentage:.1f}%)")
        print("\nAuto-Saved:")
        for level, count in self.saved_counts.items():
            print(f"  {level}: {count}")
        print(f"\nTotal saved: {sum(self.saved_counts.values())}")
        print(f"Saved to: {self.output_dir}")
        print("=" * 50)

def main():
    print("Starting Seed Detection System with Detection Levels...")
    print("Loading models...")
    
    try:
        detector = ImprovedSeedDetector()
        detector.run_detection()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
