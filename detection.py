import cv2
import numpy as np
import tensorflow as tf
import time
import os
from datetime import datetime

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
        
        # Detection thresholds
        self.NO_DETECTION_THRESHOLD = 0.15   # < 15% (lowered to better handle no-detection)
        self.LOW_THRESHOLD = 0.20            # 15-50%
        self.MID_THRESHOLD = 0.50            # 50-80%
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
        print("  NO DETECTION: < 15%")
        print("  LOW DETECTION: 15-50%")
        print("  MID DETECTION: 50-80%")
        print("  HIGH DETECTION: > 80%")
    
    def get_detection_level(self, confidence):
        """Get detection level based on confidence percentages"""
        confidence_percent = confidence * 100
        
        if confidence_percent < 15:
            return "NO DETECTION", (128, 128, 128), 1  # Gray
        elif 15 <= confidence_percent < 50:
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
        MIN_SEED_AREA = 800
        if not contours or max(cv2.contourArea(c) for c in contours) < MIN_SEED_AREA:
            return self.no_detection_result()

        frame_area = frame.shape[0] * frame.shape[1]
        total_area = sum(cv2.contourArea(c) for c in contours)

        # Reject tiny background noise (iron net holes)
        if total_area < frame_area * 0.003:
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

        # Final confidence gate
        if top_confidence < self.NO_DETECTION_THRESHOLD:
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
        
        # Create mask for seed-like colors (browns, greens, blacks)
        lower1 = np.array([0, 30, 30])
        upper1 = np.array([30, 255, 255])
        mask1 = cv2.inRange(hsv, lower1, upper1)
        
        lower2 = np.array([35, 30, 30])
        upper2 = np.array([85, 255, 255])
        mask2 = cv2.inRange(hsv, lower2, upper2)
        
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = frame.shape[0] * frame.shape[1]
        min_area = frame_area * 0.0005
        max_area = frame_area * 0.05

        
        # Filter contours by size
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:  # Seed-sized objects
                valid_contours.append(contour)
        
        return valid_contours
    
    def check_stable_detection(self, prediction):
        """Check if detection is stable across multiple frames"""
        if prediction['class'] == 'No Detection':
            self.stable_detection_count = 0
            self.current_stable_class = None
            self.current_stable_level = None
            return False
            
        current_class = prediction['class']
        current_confidence = prediction['confidence']
        level_text, _, _ = self.get_detection_level(current_confidence)
        
        # Only consider detections above NO DETECTION threshold
        if current_confidence < self.NO_DETECTION_THRESHOLD:
            self.stable_detection_count = 0
            self.current_stable_class = None
            self.current_stable_level = None
            return False
        
        # Check if same class and level as previous
        if current_class == self.current_stable_class and level_text == self.current_stable_level:
            self.stable_detection_count += 1
        else:
            self.stable_detection_count = 1
            self.current_stable_class = current_class
            self.current_stable_level = level_text
        
        # Stable detection achieved
        if self.stable_detection_count >= self.STABLE_FRAMES:
            return True
        
        return False
    
    def save_detection(self, frame, prediction, contours, level_text):
        """Save detected seed with information"""
        seed_class = prediction['class']
        confidence = prediction['confidence_percent']
        
        # Don't save duplicate detections immediately
        if seed_class == self.last_saved_class and level_text == self.last_saved_level:
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create filename with detection level
        safe_name = seed_class.replace(" ", "_")
        level_safe = level_text.replace(" ", "_")
        filename = f"{safe_name}_{level_safe}_{confidence:.1f}%_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        
        # Draw detection info on saved image
        save_frame = frame.copy()
        
        # Get level color
        _, level_color, _ = self.get_detection_level(prediction['confidence'])
        
        # Draw all contours
        if contours:
            cv2.drawContours(save_frame, contours, -1, level_color, 2)
            
            # Draw bounding box around largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            cv2.rectangle(save_frame, (x, y), (x+w, y+h), level_color, 4)
        
        # Add detection level banner
        banner_height = 100
        overlay = save_frame.copy()
        cv2.rectangle(overlay, (0, 0), (save_frame.shape[1], banner_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, save_frame, 0.3, 0, save_frame)
        
        # Add text overlay
        cv2.putText(save_frame, level_text, (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, level_color, 3)
        cv2.putText(save_frame, f"{seed_class}", (20, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(save_frame, f"Confidence: {confidence:.1f}%", (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Save image
        cv2.imwrite(filepath, save_frame)
        
        self.last_saved_class = seed_class
        self.last_saved_level = level_text
        self.saved_counts[level_text] += 1
        
        # Also save detection info to text file
        info_file = os.path.join(self.output_dir, "detection_log.txt")
        with open(info_file, 'a') as f:
            f.write(f"{timestamp} | {level_text} | {seed_class} | Confidence: {confidence:.2f}% | File: {filename}\n")
        
        return filename
    
    def draw_detection_overlay(self, frame, prediction, contours, is_stable):
        """Draw comprehensive detection information"""
        height, width = frame.shape[:2]
        
        # Create overlay
        overlay = frame.copy()
        
        # Handle no detection case
        if prediction['class'] == 'No Detection':
            # Draw semi-transparent black background for the entire frame
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Draw large "NO DETECTION" text in the center
            text = "NO DETECTION"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 4)[0]
            text_x = (width - text_size[0]) // 2
            text_y = (height + text_size[1]) // 2
            
            # Draw text with shadow for better visibility
            cv2.putText(frame, text, (text_x+2, text_y+2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4, cv2.LINE_AA)
            
            # Add instructions
            help_text = "Show a seed to detect or press 'Q' to quit"
            help_size = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
            help_x = (width - help_size[0]) // 2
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
            (20, "LOW", (0, 0, 255)),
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
                time.sleep(2)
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
        sorted_indices = np.argsort(prediction['all_predictions'])[::-1]
        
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
        cap = cv2.VideoCapture(1)
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("\nCamera initialized successfully!")
        print("\nDETECTION SYSTEM READY")
        print("=" * 50)
        print("Place seed in view for detection")
        print("System will auto-save when detection is stable")
        print("\nDetection Levels:")
        print("  NO DETECTION: < 20% (Gray)")
        print("  LOW DETECTION: 20-50% (Red)")
        print("  MID DETECTION: 50-80% (Orange)")
        print("  HIGH DETECTION: > 80% (Green)")
        print("\nControls:")
        print("  Q - Quit")
        print("  S - Manual save current frame")
        print("  R - Reset detection tracking")
        print("=" * 50)
        
        frame_count = 0
        
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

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
        
        # Cleanup
        cap.release()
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