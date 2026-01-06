#!/bin/bash

# Raspberry Pi 5 Setup Script for Seed Detection Project
# This script configures the RPi for optimal performance with the seed detection system

echo "=== Raspberry Pi 5 Seed Detection Setup ==="
echo "Setting up environment for seed detection..."

# Update system packages
echo "Updating system packages..."
sudo apt update && sudo apt upgrade -y

# Install system dependencies for Raspberry Pi
echo "Installing system dependencies..."
sudo apt install -y \
    python3-pip \
    python3-dev \
    python3-venv \
    cmake \
    build-essential \
    pkg-config \
    libjpeg-dev \
    libtiff5-dev \
    libpng-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libgtk-3-dev \
    libatlas-base-dev \
    gfortran \
    libgstreamer1.0-dev \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    gstreamer1.0-tools \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer1.0-0 \
    gstreamer1.0-gl \
    libgstreamer-plugins-good1.0-0

# Enable camera interface
echo "Enabling camera interface..."
sudo raspi-config nonint do_camera 0

# Enable legacy camera stack if needed
echo "Configuring camera settings..."
if ! grep -q "start_x=1" /boot/config.txt; then
    echo "start_x=1" | sudo tee -a /boot/config.txt
fi

# Set GPU memory split for camera
if ! grep -q "gpu_mem=128" /boot/config.txt; then
    echo "gpu_mem=128" | sudo tee -a /boot/config.txt
fi

# Add user to video group for camera access
echo "Adding user to video group..."
sudo usermod -a -G video $USER

# Create virtual environment
echo "Creating Python virtual environment..."
python3 -m venv venv_rpi
source venv_rpi/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install Python packages with ARM64 compatibility
echo "Installing Python packages..."
pip install --no-cache-dir \
    numpy>=1.21.0 \
    tensorflow>=2.8.0 \
    opencv-python>=4.5.5 \
    flask>=2.0.1 \
    flask-cors>=3.0.10 \
    pandas>=1.3.3 \
    scipy>=1.7.1 \
    scikit-learn>=0.24.2 \
    matplotlib>=3.4.3 \
    plotly>=5.3.1 \
    seaborn>=0.11.2 \
    streamlit>=1.2.0 \
    dash>=2.0.0 \
    dash-core-components>=2.0.0 \
    dash-html-components>=2.0.0 \
    dash-bootstrap-components>=1.0.0 \
    Pillow>=8.3.1 \
    sqlalchemy>=1.4.23 \
    python-dotenv>=0.19.0 \
    picamera>=0.6 \
    gpiozero>=1.6.0

# Create startup script
echo "Creating startup script..."
cat > start_seed_detection.sh << 'EOF'
#!/bin/bash

# Seed Detection Startup Script for Raspberry Pi
echo "Starting Seed Detection System..."

# Activate virtual environment
source venv_rpi/bin/activate

# Set display environment for GUI applications
export DISPLAY=:0

# Set camera permissions
sudo modprobe bcm2835-v4l2

# Change to project directory
cd /home/$USER/Seed_Detection_Code

# Start the main application
python3 mainapp.py

EOF

chmod +x start_seed_detection.sh

# Create systemd service for auto-start
echo "Creating systemd service..."
sudo tee /etc/systemd/system/seed-detection.service > /dev/null << EOF
[Unit]
Description=Seed Detection System
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=/home/$USER/Seed_Detection_Code
Environment=DISPLAY=:0
ExecStart=/home/$USER/Seed_Detection_Code/start_seed_detection.sh
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Enable the service
sudo systemctl daemon-reload
sudo systemctl enable seed-detection.service

# Create performance optimization script
echo "Creating performance optimization script..."
cat > optimize_rpi.sh << 'EOF'
#!/bin/bash

# Raspberry Pi Performance Optimization for Seed Detection
echo "Optimizing Raspberry Pi performance..."

# Set CPU governor to performance mode
echo 'performance' | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Disable swap for better performance (optional)
sudo dphys-swapfile swapoff
sudo dphys-swapfile uninstall
sudo systemctl disable dphys-swapfile

# Set GPU memory split
if ! grep -q "gpu_mem=256" /boot/config.txt; then
    echo "gpu_mem=256" | sudo tee -a /boot/config.txt
fi

# Enable hardware acceleration
if ! grep -q "dtoverlay=vc4-kms-v3d" /boot/config.txt; then
    echo "dtoverlay=vc4-kms-v3d" | sudo tee -a /boot/config.txt
fi

echo "Performance optimization complete!"
echo "Please reboot to apply all changes."
EOF

chmod +x optimize_rpi.sh

echo ""
echo "=== Setup Complete ==="
echo "Please reboot your Raspberry Pi to apply all changes."
echo "After reboot, you can:"
echo "1. Run './start_seed_detection.sh' to start the application"
echo "2. Run './optimize_rpi.sh' to optimize performance"
echo "3. The service will auto-start on boot"
echo ""
echo "Camera should now be properly configured for seed detection."
