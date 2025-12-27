import serial
import time
import csv
import folium
import webbrowser
import os
import threading
import pandas as pd
from folium.plugins import MarkerCluster

csv_filename = "gps_data.csv"
map_filename = "gps_map.html"

current_yield = "no detection"  # Updated externally by detection.py


def update_yield_value(value):
    global current_yield
    current_yield = value


def setup_csv():
    """Ensure CSV file exists with proper columns."""
    if not os.path.exists(csv_filename):
        with open(csv_filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Latitude", "Longitude", "Yield"])
    else:
        # Ensure correct header
        with open(csv_filename, 'r') as f:
            header = f.readline().strip()
        if header != "Timestamp,Latitude,Longitude,Yield":
            with open(csv_filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Latitude", "Longitude", "Yield"])


def clean_coord(value: str) -> float:
    """Convert '28.54° North' -> 28.54, '77.21° West' -> -77.21"""
    value = value.strip().replace("°", "")
    sign = 1
    if "South" in value or "West" in value:
        sign = -1
    for token in ["North", "South", "East", "West"]:
        value = value.replace(token, "")
    value = value.strip()
    return sign * float(value)


def update_map():
    """Generate map from all data points in the CSV."""
    if not os.path.exists(csv_filename):
        return

    df = pd.read_csv(csv_filename)
    if df.empty:
        return

    center_lat = df['Latitude'].mean()
    center_lng = df['Longitude'].mean()

    fmap = folium.Map(location=[center_lat, center_lng], zoom_start=16)
    cluster = MarkerCluster().add_to(fmap)

    color_map = {
        'low': 'red',
        'mid': 'orange',
        'high': 'green',
        'no detection': 'blue'
    }

    for _, row in df.iterrows():
        yield_val = str(row['Yield']).lower()
        color = color_map.get(yield_val, 'gray')
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            popup=f"{row['Yield'].capitalize()} Yield<br>Lat:{row['Latitude']:.5f}, Lng:{row['Longitude']:.5f}"
        ).add_to(cluster)

    fmap.save(map_filename)


def read_gps():
    ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
    time.sleep(2)
    print("Connected to ESP32 (Serial GPS)")

    setup_csv()
    webbrowser.open('file://' + os.path.realpath(map_filename))  # Open map once

    while True:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith("LAT:"):
                try:
                    # Example: LAT:28.54° North,LNG:77.21° East
                    parts = line.split(',')
                    lat_raw = parts[0].split(':')[1]
                    lng_raw = parts[1].split(':')[1]

                    lat = clean_coord(lat_raw)
                    lng = clean_coord(lng_raw)
                    yield_val = current_yield

                    print(f"[OK] Parsed -> Lat: {lat}, Lng: {lng}, Yield: {yield_val}")

                    # Append to CSV
                    with open(csv_filename, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), lat, lng, yield_val])
                        f.flush()
                    print("[SAVED] Row added to gps_data.csv")

                    # Update map asynchronously
                    threading.Thread(target=update_map, daemon=True).start()

                except Exception as e:
                    print("[ERROR] Invalid GPS data:", line, "| Error:", e)
            else:
                print("[MSG]", line)
        time.sleep(1)


def main():
    read_gps()


if __name__ == "__main__":
    main()
