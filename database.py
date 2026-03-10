"""
Database operations for Traffic Control System
SQLite database with traffic data and simulation results
"""
import sqlite3
import json
import pandas as pd
from datetime import datetime, timedelta
import os
from typing import Dict, List, Any, Optional

class TrafficDatabase:
    """Database handler for traffic control system"""
    
    def __init__(self, db_path="data/traffic_data.db"):
        self.db_path = db_path
        self.connection = None
        self._init_database()
    
    def _init_database(self):
        """Initialize database with required tables"""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
            self.connection = sqlite3.connect(self.db_path)
            cursor = self.connection.cursor()
            
            cursor.execute("PRAGMA foreign_keys = ON")
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS intersections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    location TEXT,
                    latitude REAL,
                    longitude REAL,
                    lanes_count INTEGER DEFAULT 4,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS simulations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    intersection_id INTEGER,
                    algorithm TEXT NOT NULL,
                    parameters TEXT,
                    start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    end_time TIMESTAMP,
                    total_steps INTEGER,
                    total_reward REAL,
                    avg_wait_time REAL,
                    max_wait_time REAL,
                    avg_queue_length REAL,
                    max_queue_length REAL,
                    total_vehicles_cleared INTEGER,
                    status TEXT DEFAULT 'running',
                    notes TEXT,
                    FOREIGN KEY (intersection_id) REFERENCES intersections(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS traffic_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulation_id INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    step INTEGER,
                    north_queue INTEGER DEFAULT 0,
                    south_queue INTEGER DEFAULT 0,
                    east_queue INTEGER DEFAULT 0,
                    west_queue INTEGER DEFAULT 0,
                    north_wait_time REAL DEFAULT 0,
                    south_wait_time REAL DEFAULT 0,
                    east_wait_time REAL DEFAULT 0,
                    west_wait_time REAL DEFAULT 0,
                    avg_wait_time REAL DEFAULT 0,
                    total_queue INTEGER DEFAULT 0,
                    current_phase INTEGER,
                    phase_duration INTEGER,
                    action_taken INTEGER,
                    reward REAL DEFAULT 0,
                    FOREIGN KEY (simulation_id) REFERENCES simulations(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS training_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    episode INTEGER,
                    total_reward REAL,
                    avg_loss REAL,
                    epsilon REAL,
                    memory_size INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_name TEXT UNIQUE,
                    file_path TEXT,
                    state_size INTEGER,
                    action_size INTEGER,
                    epsilon REAL,
                    gamma REAL,
                    learning_rate REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    performance_metrics TEXT,
                    notes TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS comparison_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulation_id INTEGER,
                    algorithm TEXT,
                    avg_wait_time REAL,
                    avg_queue_length REAL,
                    total_reward REAL,
                    vehicles_cleared INTEGER,
                    phase_changes INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (simulation_id) REFERENCES simulations(id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS realtime_traffic (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    intersection_id INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    north_queue INTEGER DEFAULT 0,
                    south_queue INTEGER DEFAULT 0,
                    east_queue INTEGER DEFAULT 0,
                    west_queue INTEGER DEFAULT 0,
                    current_phase INTEGER,
                    avg_wait_time REAL DEFAULT 0,
                    traffic_level TEXT,
                    FOREIGN KEY (intersection_id) REFERENCES intersections(id)
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_traffic_data_sim_id 
                ON traffic_data(simulation_id)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_traffic_data_timestamp 
                ON traffic_data(timestamp)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_simulations_status 
                ON simulations(status)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_realtime_intersection 
                ON realtime_traffic(intersection_id, timestamp)
            ''')
            
            self.connection.commit()
            
            cursor.execute("SELECT COUNT(*) FROM intersections")
            if cursor.fetchone()[0] == 0:
                self._insert_default_intersections()
            
            print(f"[INFO] Database initialized at {self.db_path}")
            
        except Exception as e:
            print(f"[ERROR] Failed to initialize database: {e}")
            raise
    
    def _insert_default_intersections(self):
        """Insert default Kenyan intersections"""
        intersections = [
            {
                'name': 'JKUAT Main Gate',
                'location': 'Juja, Kiambu',
                'latitude': -1.1016,
                'longitude': 37.0144,
                'lanes_count': 2,
                'description': 'Main entrance to JKUAT University - Very congested during peak hours'
            },
            {
                'name': 'Thika Road-Moi Avenue',
                'location': 'Nairobi CBD',
                'latitude': -1.2833,
                'longitude': 36.8167,
                'lanes_count': 4,
                'description': 'Major intersection in Nairobi CBD connecting Thika Road and Moi Avenue'
            },
            {
                'name': 'Mombasa-Nyali Bridge',
                'location': 'Mombasa',
                'latitude': -4.0435,
                'longitude': 39.6682,
                'lanes_count': 3,
                'description': 'Bridge connecting Mombasa Island to Nyali - Heavy coastal traffic'
            },
            {
                'name': 'Kisumu Mega City',
                'location': 'Kisumu',
                'latitude': -0.1022,
                'longitude': 34.7617,
                'lanes_count': 4,
                'description': 'Major roundabout in Kisumu city center'
            },
            {
                'name': 'Westlands Roundabout',
                'location': 'Nairobi',
                'latitude': -1.2649,
                'longitude': 36.8030,
                'lanes_count': 4,
                'description': 'Busy commercial area intersection in Westlands'
            },
            {
                'name': 'Uhuru Highway',
                'location': 'Nairobi',
                'latitude': -1.2921,
                'longitude': 36.8219,
                'lanes_count': 6,
                'description': 'Major highway through Nairobi with multiple lanes'
            }
        ]
        
        cursor = self.connection.cursor()
        for intersection in intersections:
            cursor.execute('''
                INSERT INTO intersections (name, location, latitude, longitude, lanes_count, description)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                intersection['name'],
                intersection['location'],
                intersection['latitude'],
                intersection['longitude'],
                intersection['lanes_count'],
                intersection['description']
            ))
        
        self.connection.commit()
        print(f"[INFO] Inserted {len(intersections)} default intersections")
    
    def create_simulation(self, name, intersection_id=None, algorithm='dqn', parameters=None):
        """Create a new simulation record"""
        try:
            cursor = self.connection.cursor()
            
            if parameters and isinstance(parameters, dict):
                parameters = json.dumps(parameters)
            
            cursor.execute('''
                INSERT INTO simulations (name, intersection_id, algorithm, parameters, status)
                VALUES (?, ?, ?, ?, 'running')
            ''', (name, intersection_id, algorithm, parameters))
            
            simulation_id = cursor.lastrowid
            self.connection.commit()
            
            print(f"[INFO] Created simulation: {name} (ID: {simulation_id})")
            return simulation_id
            
        except Exception as e:
            print(f"[ERROR] Failed to create simulation: {e}")
            return None
    
    def log_traffic_data(self, simulation_id, step, traffic_state, action=None, reward=0):
        """Log traffic data for a simulation step"""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute('''
                INSERT INTO traffic_data 
                (simulation_id, step, north_queue, south_queue, east_queue, west_queue,
                 north_wait_time, south_wait_time, east_wait_time, west_wait_time,
                 avg_wait_time, total_queue, current_phase, phase_duration,
                 action_taken, reward)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                simulation_id,
                step,
                traffic_state.get('north_queue', 0),
                traffic_state.get('south_queue', 0),
                traffic_state.get('east_queue', 0),
                traffic_state.get('west_queue', 0),
                traffic_state.get('north_wait', 0),
                traffic_state.get('south_wait', 0),
                traffic_state.get('east_wait', 0),
                traffic_state.get('west_wait', 0),
                traffic_state.get('avg_wait_time', 0),
                traffic_state.get('total_queue', 0),
                traffic_state.get('current_phase', 0),
                traffic_state.get('phase_duration', 0),
                action,
                reward
            ))
            
            if step % 100 == 0:
                self.connection.commit()
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to log traffic data: {e}")
            return False
    
    def log_realtime_traffic(self, intersection_id, traffic_state):
        """Log real-time traffic data for an intersection"""
        try:
            cursor = self.connection.cursor()
            
            total_queue = sum([
                traffic_state.get('north_queue', 0),
                traffic_state.get('south_queue', 0),
                traffic_state.get('east_queue', 0),
                traffic_state.get('west_queue', 0)
            ])
            
            if total_queue >= 15:
                traffic_level = "HIGH"
            elif total_queue >= 8:
                traffic_level = "MODERATE"
            else:
                traffic_level = "LOW"
            
            cursor.execute('''
                INSERT INTO realtime_traffic 
                (intersection_id, north_queue, south_queue, east_queue, west_queue,
                 current_phase, avg_wait_time, traffic_level)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                intersection_id,
                traffic_state.get('north_queue', 0),
                traffic_state.get('south_queue', 0),
                traffic_state.get('east_queue', 0),
                traffic_state.get('west_queue', 0),
                traffic_state.get('current_phase', 0),
                traffic_state.get('avg_wait_time', 0),
                traffic_level
            ))
            
            self.connection.commit()
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to log real-time traffic: {e}")
            return False
    
    def complete_simulation(self, simulation_id, statistics):
        """Mark simulation as completed and store final statistics"""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute('''
                UPDATE simulations 
                SET end_time = CURRENT_TIMESTAMP,
                    total_steps = ?,
                    total_reward = ?,
                    avg_wait_time = ?,
                    max_wait_time = ?,
                    avg_queue_length = ?,
                    max_queue_length = ?,
                    total_vehicles_cleared = ?,
                    status = 'completed'
                WHERE id = ?
            ''', (
                statistics.get('total_steps', 0),
                statistics.get('total_reward', 0),
                statistics.get('avg_wait_time', 0),
                statistics.get('max_wait_time', 0),
                statistics.get('avg_queue', 0),
                statistics.get('max_queue', 0),
                statistics.get('total_vehicles_cleared', 0),
                simulation_id
            ))
            
            self.connection.commit()
            print(f"[INFO] Simulation {simulation_id} marked as completed")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to complete simulation: {e}")
            return False
    
    def log_training(self, model_name, episode, total_reward, avg_loss, epsilon, memory_size):
        """Log training progress"""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute('''
                INSERT INTO training_logs 
                (model_name, episode, total_reward, avg_loss, epsilon, memory_size)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (model_name, episode, total_reward, avg_loss, epsilon, memory_size))
            
            self.connection.commit()
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to log training: {e}")
            return False
    
    def save_model_version(self, version_name, file_path, agent, performance_metrics=None):
        """Save model version information"""
        try:
            cursor = self.connection.cursor()
            
            metrics_json = json.dumps(performance_metrics) if performance_metrics else None
            
            cursor.execute('''
                INSERT OR REPLACE INTO model_versions 
                (version_name, file_path, state_size, action_size, epsilon, 
                 gamma, learning_rate, performance_metrics)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                version_name,
                file_path,
                agent.state_size,
                agent.action_size,
                agent.epsilon,
                agent.gamma,
                agent.learning_rate,
                metrics_json
            ))
            
            self.connection.commit()
            print(f"[INFO] Saved model version: {version_name}")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to save model version: {e}")
            return False
    
    def get_simulation_data(self, simulation_id, limit=1000):
        """Get traffic data for a simulation"""
        try:
            query = '''
                SELECT * FROM traffic_data 
                WHERE simulation_id = ? 
                ORDER BY step
                LIMIT ?
            '''
            df = pd.read_sql_query(query, self.connection, params=(simulation_id, limit))
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get simulation data: {e}")
            return pd.DataFrame()
    
    def get_simulation_stats(self, simulation_id):
        """Get statistics for a simulation"""
        try:
            query = '''
                SELECT s.*, i.name as intersection_name, i.location as intersection_location
                FROM simulations s
                LEFT JOIN intersections i ON s.intersection_id = i.id
                WHERE s.id = ?
            '''
            df = pd.read_sql_query(query, self.connection, params=(simulation_id,))
            
            if not df.empty:
                row = df.iloc[0]
                result = row.to_dict()
                if result.get('parameters'):
                    try:
                        result['parameters'] = json.loads(result['parameters'])
                    except:
                        pass
                return result
            return {}
            
        except Exception as e:
            print(f"[ERROR] Failed to get simulation stats: {e}")
            return {}
    
    def get_recent_simulations(self, limit=10):
        """Get recent simulations"""
        try:
            query = '''
                SELECT s.*, i.name as intersection_name, i.location as intersection_location
                FROM simulations s
                LEFT JOIN intersections i ON s.intersection_id = i.id
                ORDER BY s.start_time DESC
                LIMIT ?
            '''
            df = pd.read_sql_query(query, self.connection, params=(limit,))
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get recent simulations: {e}")
            return pd.DataFrame()
    
    def get_simulation_summary(self, days=7):
        """Get simulation summary for the last N days"""
        try:
            query = '''
                SELECT 
                    algorithm,
                    COUNT(*) as total_simulations,
                    AVG(total_reward) as avg_reward,
                    AVG(avg_wait_time) as avg_wait_time,
                    AVG(total_vehicles_cleared) as avg_vehicles_cleared,
                    AVG(total_steps) as avg_steps
                FROM simulations 
                WHERE status = 'completed' 
                    AND start_time >= datetime('now', ?)
                GROUP BY algorithm
                ORDER BY avg_reward DESC
            '''
            df = pd.read_sql_query(query, self.connection, params=(f'-{days} days',))
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get simulation summary: {e}")
            return pd.DataFrame()
    
    def get_training_history(self, model_name=None, limit=100):
        """Get training history"""
        try:
            if model_name:
                query = '''
                    SELECT * FROM training_logs 
                    WHERE model_name = ?
                    ORDER BY episode
                    LIMIT ?
                '''
                df = pd.read_sql_query(query, self.connection, params=(model_name, limit))
            else:
                query = '''
                    SELECT * FROM training_logs 
                    ORDER BY timestamp DESC
                    LIMIT ?
                '''
                df = pd.read_sql_query(query, self.connection, params=(limit,))
            
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get training history: {e}")
            return pd.DataFrame()
    
    def get_intersections(self):
        """Get all intersections"""
        try:
            query = '''
                SELECT * FROM intersections 
                ORDER BY name
            '''
            df = pd.read_sql_query(query, self.connection)
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get intersections: {e}")
            return pd.DataFrame()
    
    def get_intersection_by_name(self, name):
        """Get intersection by name"""
        try:
            query = '''
                SELECT * FROM intersections 
                WHERE name LIKE ?
                LIMIT 1
            '''
            df = pd.read_sql_query(query, self.connection, params=(f'%{name}%',))
            
            if not df.empty:
                return df.iloc[0].to_dict()
            return None
            
        except Exception as e:
            print(f"[ERROR] Failed to get intersection by name: {e}")
            return None
    
    def get_algorithm_comparison(self, simulation_id):
        """Get comparison results for algorithms"""
        try:
            query = '''
                SELECT * FROM comparison_results 
                WHERE simulation_id = ?
                ORDER BY avg_wait_time
            '''
            df = pd.read_sql_query(query, self.connection, params=(simulation_id,))
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get algorithm comparison: {e}")
            return pd.DataFrame()
    
    def get_realtime_traffic(self, intersection_id, limit=20):
        """Get real-time traffic data for an intersection"""
        try:
            query = '''
                SELECT * FROM realtime_traffic 
                WHERE intersection_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            '''
            df = pd.read_sql_query(query, self.connection, params=(intersection_id, limit))
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to get real-time traffic: {e}")
            return pd.DataFrame()
    
    def get_current_traffic_level(self, intersection_id):
        """Get current traffic level for an intersection"""
        try:
            query = '''
                SELECT traffic_level, timestamp
                FROM realtime_traffic 
                WHERE intersection_id = ?
                ORDER BY timestamp DESC
                LIMIT 1
            '''
            df = pd.read_sql_query(query, self.connection, params=(intersection_id,))
            
            if not df.empty:
                return df.iloc[0].to_dict()
            return {'traffic_level': 'UNKNOWN', 'timestamp': None}
            
        except Exception as e:
            print(f"[ERROR] Failed to get current traffic level: {e}")
            return {'traffic_level': 'ERROR', 'timestamp': None}
    
    def add_comparison_result(self, simulation_id, algorithm, metrics):
        """Add algorithm comparison result"""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute('''
                INSERT INTO comparison_results 
                (simulation_id, algorithm, avg_wait_time, avg_queue_length, 
                 total_reward, vehicles_cleared, phase_changes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                simulation_id,
                algorithm,
                metrics.get('avg_wait_time', 0),
                metrics.get('avg_queue', 0),
                metrics.get('total_reward', 0),
                metrics.get('total_vehicles_cleared', 0),
                metrics.get('phase_changes', 0)
            ))
            
            self.connection.commit()
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to add comparison result: {e}")
            return False
    
    def cleanup_old_data(self, days_to_keep=30):
        """Clean up old data"""
        try:
            cursor = self.connection.cursor()
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            cursor.execute('''
                DELETE FROM traffic_data 
                WHERE timestamp < ?
            ''', (cutoff_date,))
            
            cursor.execute('''
                DELETE FROM simulations 
                WHERE end_time < ? AND status = 'completed'
            ''', (cutoff_date,))
            
            cursor.execute('''
                DELETE FROM training_logs 
                WHERE timestamp < ?
            ''', (cutoff_date,))
            
            cursor.execute('''
                DELETE FROM realtime_traffic 
                WHERE timestamp < ?
            ''', (cutoff_date,))
            
            self.connection.commit()
            
            deleted_rows = cursor.rowcount
            print(f"[INFO] Cleaned up {deleted_rows} old records")
            
            return deleted_rows
            
        except Exception as e:
            print(f"[ERROR] Failed to cleanup old data: {e}")
            return 0
    
    def get_database_stats(self):
        """Get database statistics"""
        try:
            stats = {}
            cursor = self.connection.cursor()
            
            tables = ['intersections', 'simulations', 'traffic_data', 'training_logs', 
                     'model_versions', 'comparison_results', 'realtime_traffic']
            
            for table in tables:
                cursor.execute(f'SELECT COUNT(*) FROM {table}')
                stats[f'{table}_count'] = cursor.fetchone()[0]
            
            cursor.execute('''
                SELECT COUNT(*) FROM simulations 
                WHERE status = 'running'
            ''')
            stats['active_simulations'] = cursor.fetchone()[0]
            
            cursor.execute("PRAGMA page_count")
            page_count = cursor.fetchone()[0]
            cursor.execute("PRAGMA page_size")
            page_size = cursor.fetchone()[0]
            stats['database_size_mb'] = (page_count * page_size) / (1024 * 1024)
            
            cursor.execute('''
                SELECT MIN(timestamp), MAX(timestamp) FROM traffic_data
            ''')
            result = cursor.fetchone()
            stats['oldest_record'] = result[0]
            stats['newest_record'] = result[1]
            
            cursor.execute('''
                SELECT 
                    COUNT(DISTINCT simulation_id) as total_simulations,
                    SUM(total_vehicles_cleared) as total_vehicles_cleared,
                    AVG(avg_wait_time) as overall_avg_wait_time
                FROM simulations 
                WHERE status = 'completed'
            ''')
            result = cursor.fetchone()
            stats['total_completed_simulations'] = result[0] or 0
            stats['total_vehicles_cleared_all'] = result[1] or 0
            stats['overall_avg_wait_time'] = result[2] or 0
            
            return stats
            
        except Exception as e:
            print(f"[ERROR] Failed to get database stats: {e}")
            return {}
    
    def export_simulation_to_csv(self, simulation_id, output_dir="data/exports"):
        """Export simulation data to CSV"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            data_df = self.get_simulation_data(simulation_id, limit=1000000)  
            stats = self.get_simulation_stats(simulation_id)
            
            if data_df.empty:
                print(f"[WARNING] No data found for simulation {simulation_id}")
                return None
            
            sim_name = stats.get('name', f'simulation_{simulation_id}').replace(' ', '_')
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{sim_name}_{timestamp}.csv"
            filepath = os.path.join(output_dir, filename)
            
            data_df.to_csv(filepath, index=False)
            
            stats_filename = f"{sim_name}_{timestamp}_stats.json"
            stats_filepath = os.path.join(output_dir, stats_filename)
            
            with open(stats_filepath, 'w') as f:
                json.dump(stats, f, indent=2, default=str)
            
            print(f"[INFO] Exported simulation {simulation_id} to {filepath}")
            return filepath
            
        except Exception as e:
            print(f"[ERROR] Failed to export to CSV: {e}")
            return None
    
    def export_all_simulations(self, output_dir="data/exports/all_simulations"):
        """Export all simulations to CSV files"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            simulations = self.get_recent_simulations(limit=1000)
            
            exported_files = []
            for _, sim in simulations.iterrows():
                sim_id = sim['id']
                filepath = self.export_simulation_to_csv(sim_id, output_dir)
                if filepath:
                    exported_files.append(filepath)
            
            print(f"[INFO] Exported {len(exported_files)} simulations to {output_dir}")
            return exported_files
            
        except Exception as e:
            print(f"[ERROR] Failed to export all simulations: {e}")
            return []
    
    def backup_database(self, backup_dir="data/backups"):
        """Create a backup of the database"""
        try:
            os.makedirs(backup_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = os.path.join(backup_dir, f"traffic_db_backup_{timestamp}.db")
            
            if self.connection:
                self.connection.close()
            
            import shutil
            shutil.copy2(self.db_path, backup_path)
            
            self.connection = sqlite3.connect(self.db_path)
            
            print(f"[INFO] Database backed up to {backup_path}")
            return backup_path
            
        except Exception as e:
            print(f"[ERROR] Failed to backup database: {e}")
            try:
                self.connection = sqlite3.connect(self.db_path)
            except:
                pass
            return None
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            print("[INFO] Database connection closed")