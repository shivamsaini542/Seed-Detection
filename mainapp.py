import threading
import time
from detection import ImprovedSeedDetector
from web_server import start_webapp
from gps_data import main as run_gps_data  # assumes gps_data.py has a main loop

def run_detection():
    detector = ImprovedSeedDetector()
    detector.run_detection()

def run_webapp():
    start_webapp()

def run_gps():
    run_gps_data()

if __name__ == "__main__":
    print("=== Main Application Starting ===")

    # Each subsystem runs in its own thread
    t1 = threading.Thread(target=run_detection, daemon=True)
    t2 = threading.Thread(target=run_webapp, daemon=True)
    t3 = threading.Thread(target=run_gps, daemon=True)

    t1.start()
    t2.start()
    t3.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down all modules...")
