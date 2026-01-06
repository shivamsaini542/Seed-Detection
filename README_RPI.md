# Seed Detection System - Raspberry Pi 5 Compatibility

This project has been optimized for Raspberry Pi 5 while maintaining full compatibility with Windows and Linux systems.

## Raspberry Pi 5 Setup Instructions

### 1. Hardware Requirements
- Raspberry Pi 5 (recommended)
- MicroSD card (32GB+ Class 10)
- USB camera or Raspberry Pi Camera Module
- Power supply (27W USB-C for RPi 5)
- Optional: Monitor with HDMI cable

### 2. Quick Setup (Recommended)

Run the automated setup script:

```bash
# Copy project to Raspberry Pi
scp -r Seed_Detection_Code pi@your_rpi_ip:~/

# SSH into your Raspberry Pi
ssh pi@your_rpi_ip

# Navigate to project directory
cd ~/Seed_Detection_Code

# Make setup script executable and run it
chmod +x setup_rpi.sh
./setup_rpi.sh
```

### 3. Manual Setup

If you prefer manual setup:

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install system dependencies
sudo apt install -y python3-pip python3-dev python3-venv cmake build-essential pkg-config

# Install camera dependencies
sudo apt install -y libjpeg-dev libtiff5-dev libpng-dev libavcodec-dev libavformat-dev libswscale-dev libv4l-dev

# Enable camera interface
sudo raspi-config nonint do_camera 0

# Add user to video group
sudo usermod -a -G video $USER

# Create virtual environment
python3 -m venv venv_rpi
source venv_rpi/bin/activate

# Install Python packages
pip install -r requirements.txt
```

### 4. Camera Configuration

The project includes a smart camera handler that automatically detects and configures cameras for Raspberry Pi:

- **USB Cameras**: Automatically detected and configured
- **Raspberry Pi Camera**: Supported via picamera library
- **Fallback Options**: Multiple camera indices tried automatically

### 5. Running the Application

#### Method 1: Using the startup script
```bash
./start_seed_detection.sh
```

#### Method 2: Manual startup
```bash
source venv_rpi/bin/activate
python3 mainapp.py
```

#### Method 3: As a system service (auto-start on boot)
```bash
sudo systemctl start seed-detection
sudo systemctl enable seed-detection  # Enable auto-start
```

### 6. Performance Optimization

For optimal performance on Raspberry Pi 5:

```bash
# Run performance optimization script
./optimize_rpi.sh

# Or manually set CPU governor
echo 'performance' | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## Key Features for Raspberry Pi

### 1. Smart Camera Handler (`camera_handler.py`)
- Automatic camera detection for RPi
- Support for both USB and Pi cameras
- Fallback options for different camera types
- Optimized settings for ARM64 architecture

### 2. Configuration Management (`rpi_config.py`)
- RPi-specific optimizations
- Automatic environment setup
- Performance tuning for ARM64
- Memory management for constrained environments

### 3. Updated Dependencies
- ARM64-compatible package versions
- Optimized TensorFlow for ARM64
- Hardware-accelerated OpenCV
- Reduced memory footprint

### 4. Performance Features
- Multi-threading optimization for 4-core RPi 5
- GPU acceleration support
- Memory-efficient processing
- Adaptive frame rates

## Troubleshooting

### Camera Issues
```bash
# Check camera devices
ls /dev/video*

# Test camera with v4l2
v4l2-ctl --list-devices

# Check camera permissions
groups $USER  # Should include 'video'
```

### Performance Issues
```bash
# Check CPU temperature
vcgencmd measure_temp

# Monitor CPU usage
top

# Check memory usage
free -h
```

### Model Loading Issues
```bash
# Check TensorFlow installation
python3 -c "import tensorflow as tf; print(tf.__version__)"

# Verify model files
ls -la trainedModels/
```

## File Structure

```
Seed_Detection_Code/
├── detection.py              # Main detection system (RPi compatible)
├── camera_handler.py         # Smart camera handling for RPi
├── rpi_config.py            # RPi-specific configuration
├── mainapp.py               # Main application entry point
├── web_server.py            # Flask web server
├── setup_rpi.sh             # Automated setup script
├── start_seed_detection.sh   # Startup script
├── optimize_rpi.sh          # Performance optimization
├── requirements.txt         # ARM64-compatible dependencies
├── trainedModels/           # Pre-trained models
├── detected_seeds/          # Output directory (auto-created)
└── README_RPI.md           # This file
```

## Configuration Options

### Camera Settings
Edit `rpi_config.py` to modify:
- Camera resolution and FPS
- Camera type (USB vs Pi camera)
- Buffer sizes

### Performance Settings
- Thread counts for multi-core processing
- Memory usage limits
- GPU acceleration options

### Path Settings
- Output directories
- Model paths
- Temporary file locations

## Web Interface

Access the web interface at:
- Main dashboard: `http://your_rpi_ip:5000`
- GPS data: `http://your_rpi_ip:5000/gps_data`
- Yield map: `http://your_rpi_ip:5000/yieldmap`

## System Requirements

### Minimum
- Raspberry Pi 4B (4GB RAM)
- 16GB microSD card
- USB camera

### Recommended
- Raspberry Pi 5 (8GB RAM)
- 32GB+ microSD card (Class 10)
- High-quality USB camera or Pi Camera Module v3
- 27W USB-C power supply

## Notes

1. **Performance**: The system is optimized but may run slower on older RPi models
2. **Memory**: TensorFlow models require significant RAM; 8GB recommended
3. **Storage**: Ensure adequate space for saved detections and logs
4. **Camera**: Some USB cameras may require additional configuration
5. **Network**: Web interface requires network connection

## Support

For issues specific to Raspberry Pi:
1. Check the troubleshooting section above
2. Ensure all dependencies are properly installed
3. Verify camera permissions and configuration
4. Monitor system resources (CPU, memory, temperature)

The system maintains full backward compatibility with Windows and Linux systems while providing optimized performance for Raspberry Pi 5.
