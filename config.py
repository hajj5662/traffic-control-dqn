"""
Configuration settings for Traffic Control System
"""
import os
from datetime import datetime

class Config:
    """Configuration class for the application"""
    
    APP_NAME = "Traffic Control System using DQN"
    VERSION = "1.0.0"
    DEBUG = True
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'jkuat-traffic-dqn-2026-secret'
    
    UNIVERSITY = "Jomo Kenyatta University of Agriculture and Technology"
    FACULTY = "School of Computing and Information Technology"
    COURSE = "BSc. Information Technology"
    STUDENT = "Abdirizak Edin Abdi"
    REGISTRATION = "SCT221-C004-0259/2022"
    SUPERVISOR = "Dr. Judy Gateri"
    YEAR = 2026
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')
    STATIC_DIR = os.path.join(BASE_DIR, 'static')
    
    DATABASE_PATH = os.path.join(DATA_DIR, 'traffic_data.db')
    EXPORTS_DIR = os.path.join(DATA_DIR, 'exports')
    
    DQN_CONFIG = {
        'state_size': 13,          
        'action_size': 4,          
        'memory_size': 2000,        
        'batch_size': 32,         
        'gamma': 0.95,             
        'epsilon': 1.0,             
        'epsilon_min': 0.01,      
        'epsilon_decay': 0.995,   
        'learning_rate': 0.001,    
        'target_update_freq': 10,   
    }
    
    TRAFFIC_CONFIG = {
        'max_queue_length': 20,     
        'min_green_time': 10,       
        'max_green_time': 60,     
        'yellow_time': 3,           
        'normal_arrival_rate': 0.3, 
        'peak_arrival_rate': 0.6,   
        'night_arrival_rate': 0.1,  
        'emergency_probability': 0.01,  
        'simulation_steps': 1000,   
    }
    
    TRAFFIC_PATTERNS = {
        'peak_hours': [
            (7, 10),    
            (16, 19)    
        ],
        'intersections': {
            'jkuat_gate': {
                'name': 'JKUAT Main Gate',
                'location': 'Juja, Kiambu',
                'lanes': 2,
                'peak_congestion': 0.9,  
                'description': 'University entrance with student traffic'
            },
            'thika_moi': {
                'name': 'Thika Road-Moi Avenue',
                'location': 'Nairobi CBD',
                'lanes': 4,
                'peak_congestion': 0.8,
                'description': 'Major CBD intersection'
            },
            'mombasa_nyali': {
                'name': 'Mombasa-Nyali Bridge',
                'location': 'Mombasa',
                'lanes': 3,
                'peak_congestion': 0.7,
                'description': 'Coastal traffic bridge'
            },
            'kisumu_mega': {
                'name': 'Kisumu Mega City',
                'location': 'Kisumu',
                'lanes': 4,
                'peak_congestion': 0.6,
                'description': 'Lake city roundabout'
            },
            'westlands': {
                'name': 'Westlands Roundabout',
                'location': 'Nairobi',
                'lanes': 4,
                'peak_congestion': 0.85,
                'description': 'Commercial area intersection'
            },
            'uhuru_highway': {
                'name': 'Uhuru Highway',
                'location': 'Nairobi',
                'lanes': 6,
                'peak_congestion': 0.75,
                'description': 'Multi-lane highway'
            }
        }
    }
    
    ALGORITHMS = {
        'dqn': {
            'name': 'Deep Q-Network',
            'description': 'AI-based adaptive control using reinforcement learning',
            'color': '#28a745'  
        },
        'fixed': {
            'name': 'Fixed-Time Control',
            'description': 'Traditional fixed timing for each phase',
            'color': '#007bff'  
        },
        'random': {
            'name': 'Random Control',
            'description': 'Random phase selection (baseline)',
            'color': '#dc3545'  
        },
        'adaptive': {
            'name': 'Adaptive Control',
            'description': 'Rule-based adaptive control',
            'color': '#ffc107'  
        }
    }
    
    WEB_CONFIG = {
        'host': '0.0.0.0',
        'port': 5000,
        'refresh_interval': 5000,  
        'chart_points': 50,        
    }
    
    TRAINING_CONFIG = {
        'default_episodes': 100,
        'save_interval': 10,
        'evaluation_episodes': 10,
        'model_save_path': os.path.join(MODELS_DIR, 'dqn_model.h5'),
    }
    
    METRICS_THRESHOLDS = {
        'excellent_wait_time': 30,     
        'good_wait_time': 60,         
        'poor_wait_time': 120,         
        'excellent_queue': 5,        
        'good_queue': 10,             
        'poor_queue': 15,          
    }
    
    @classmethod
    def init_directories(cls):
        """Initialize required directories"""
        directories = [
            cls.DATA_DIR,
            cls.MODELS_DIR,
            cls.EXPORTS_DIR,
            os.path.join(cls.STATIC_DIR, 'css'),
            os.path.join(cls.STATIC_DIR, 'js'),
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"[INFO] Created directory: {directory}")
    
    @classmethod
    def get_peak_status(cls):
        """Check if current time is peak hour"""
        current_hour = datetime.now().hour
        for start, end in cls.TRAFFIC_PATTERNS['peak_hours']:
            if start <= current_hour <= end:
                return True
        return False
    
    @classmethod
    def get_traffic_rate(cls):
        """Get current traffic arrival rate based on time"""
        current_hour = datetime.now().hour
        
        if cls.get_peak_status():
            return cls.TRAFFIC_CONFIG['peak_arrival_rate']
        elif 22 <= current_hour or current_hour <= 5:  
            return cls.TRAFFIC_CONFIG['night_arrival_rate']
        else:
            return cls.TRAFFIC_CONFIG['normal_arrival_rate']
    
    @classmethod
    def get_intersection_info(cls, intersection_key):
        """Get information for a specific intersection"""
        return cls.TRAFFIC_PATTERNS['intersections'].get(intersection_key, {})
    
    @classmethod
    def get_algorithm_info(cls, algorithm_key):
        """Get information for a specific algorithm"""
        return cls.ALGORITHMS.get(algorithm_key, {})