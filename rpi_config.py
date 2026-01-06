# Raspberry Pi 5 Configuration for Seed Detection Project
# This file contains RPi-specific settings and optimizations

import os
import platform

class RPiConfig:
    """Raspberry Pi specific configuration"""
    
    def __init__(self):
        self.is_raspberry_pi = self._detect_raspberry_pi()
        self.config = self._get_config()
    
    def _detect_raspberry_pi(self):
        """Detect if running on Raspberry Pi"""
        try:
            with open('/proc/cpuinfo', 'r') as f:
                cpuinfo = f.read()
                return 'Raspberry Pi' in cpuinfo or 'BCM' in cpuinfo
        except:
            return False
    
    def _get_config(self):
        """Get RPi-specific configuration"""
        if self.is_raspberry_pi:
            return {
                # Camera settings for RPi
                'camera': {
                    'default_index': 0,
                    'max_resolution': (1920, 1080),
                    'preferred_resolution': (1280, 720),
                    'fps': 30,
                    'use_picamera': False,  # Set to True if using Pi camera
                    'buffer_size': 1
                },
                
                # Performance settings
                'performance': {
                    'use_gpu': True,  # RPi 5 has better GPU support
                    'num_threads': 4,  # RPi 5 has 4 cores
                    'batch_size': 1,
                    'optimize_for_speed': True
                },
                
                # TensorFlow settings for ARM64
                'tensorflow': {
                    'inter_op_parallelism_threads': 2,
                    'intra_op_parallelism_threads': 2,
                    'use_xla': False  # XLA might not be stable on ARM64
                },
                
                # OpenCV settings
                'opencv': {
                    'use_optimized': True,
                    'buffer_count': 2,
                    'auto_focus': True
                },
                
                # File paths (RPi specific)
                'paths': {
                    'models': 'trainedModels',
                    'output': '/home/pi/detected_seeds',
                    'logs': '/home/pi/detection_logs',
                    'temp': '/tmp/seed_detection'
                },
                
                # Memory management
                'memory': {
                    'max_memory_usage': 512,  # MB
                    'cleanup_interval': 100,  # frames
                    'use_memory_mapping': False
                }
            }
        else:
            # Windows/Linux defaults
            return {
                'camera': {
                    'default_index': 1,
                    'max_resolution': (1920, 1080),
                    'preferred_resolution': (1280, 720),
                    'fps': 60,
                    'use_picamera': False,
                    'buffer_size': 2
                },
                
                'performance': {
                    'use_gpu': True,
                    'num_threads': 8,
                    'batch_size': 1,
                    'optimize_for_speed': True
                },
                
                'tensorflow': {
                    'inter_op_parallelism_threads': 4,
                    'intra_op_parallelism_threads': 4,
                    'use_xla': True
                },
                
                'opencv': {
                    'use_optimized': True,
                    'buffer_count': 3,
                    'auto_focus': True
                },
                
                'paths': {
                    'models': 'trainedModels',
                    'output': 'detected_seeds',
                    'logs': 'detection_logs',
                    'temp': 'temp'
                },
                
                'memory': {
                    'max_memory_usage': 2048,  # MB
                    'cleanup_interval': 200,
                    'use_memory_mapping': True
                }
            }
    
    def get_config(self):
        """Get the configuration dictionary"""
        return self.config
    
    def setup_environment(self):
        """Setup RPi-specific environment variables and settings"""
        if self.is_raspberry_pi:
            # Set environment variables for better performance
            os.environ['OPENBLAS_NUM_THREADS'] = str(self.config['performance']['num_threads'])
            os.environ['OMP_NUM_THREADS'] = str(self.config['performance']['num_threads'])
            os.environ['TF_NUM_INTEROP_THREADS'] = str(self.config['tensorflow']['inter_op_parallelism_threads'])
            os.environ['TF_NUM_INTRAOP_THREADS'] = str(self.config['tensorflow']['intra_op_parallelism_threads'])
            
            # Create necessary directories
            for path_key, path_value in self.config['paths'].items():
                if path_key != 'models':  # Models should already exist
                    os.makedirs(path_value, exist_ok=True)
            
            print("Raspberry Pi environment configured successfully")
        else:
            print("Running on non-RPi system, using default configuration")
    
    def get_camera_config(self):
        """Get camera-specific configuration"""
        return self.config['camera']
    
    def get_performance_config(self):
        """Get performance-related configuration"""
        return self.config['performance']
    
    def get_paths_config(self):
        """Get file paths configuration"""
        return self.config['paths']

# Global configuration instance
rpi_config = RPiConfig()
