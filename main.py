"""
Main entry point for Traffic Control System
Integrates database, environment, and simulator
"""
import sys
import os
import json
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database import TrafficDatabase
from traffic_environment import TrafficEnvironment
from traffic_simulator import TrafficSimulator

try:
    from dqn_agent import DQNAgent
    DQN_AVAILABLE = True
except ImportError:
    print("[WARNING] DQNAgent not available. Running without AI control.")
    DQN_AVAILABLE = False

class TrafficControlSystem:
    """Main traffic control system integrating all components"""
    
    def __init__(self, config_path="config.json"):
        """Initialize the traffic control system"""
        self.config = self.load_config(config_path)
        
        self.db = TrafficDatabase(self.config.get('database_path', 'data/traffic_data.db'))
        
        self.env = None
        self.agent = None
        self.simulator = None
        
        self.current_simulation_id = None
        self.is_running = False
        self.is_paused = False
        
        print("[INFO] Traffic Control System initialized")
    
    def load_config(self, config_path):
        """Load configuration from JSON file"""
        default_config = {
            'database_path': 'data/traffic_data.db',
            'default_intersection': 'JKUAT Main Gate',
            'default_algorithm': 'dqn',
            'default_steps': 1000,
            'model_path': 'models/dqn_model.h5',
            'render_enabled': True,
            'save_plots': True,
            'plot_dir': 'plots',
            'memory_size': 2000,
            'batch_size': 32,
            'gamma': 0.95,
            'epsilon': 1.0,
            'epsilon_min': 0.01,
            'epsilon_decay': 0.995,
            'learning_rate': 0.001,
            'api_port': 5000,
            'backup_dir': 'data/backups',
            'export_dir': 'data/exports',
            'cleanup_days': 30
        }
        
        try:
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        except FileNotFoundError:
            print(f"[WARNING] Config file {config_path} not found. Using defaults.")
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(default_config, f, indent=2)
        
        return default_config
    
    def initialize_agent(self, state_size, action_size):
        """Initialize DQN agent"""
        if not DQN_AVAILABLE:
            print("[ERROR] DQNAgent not available. Please install required dependencies.")
            return None
        
        try:
            agent = DQNAgent(
                state_size=state_size,
                action_size=action_size,
                memory_size=self.config.get('memory_size', 2000),
                batch_size=self.config.get('batch_size', 32),
                gamma=self.config.get('gamma', 0.95),
                epsilon=self.config.get('epsilon', 1.0),
                epsilon_min=self.config.get('epsilon_min', 0.01),
                epsilon_decay=self.config.get('epsilon_decay', 0.995),
                learning_rate=self.config.get('learning_rate', 0.001)
            )
            
            model_path = self.config.get('model_path')
            if os.path.exists(model_path):
                agent.load(model_path)
                print(f"[INFO] Loaded pre-trained model from {model_path}")
            
            return agent
        except Exception as e:
            print(f"[ERROR] Failed to initialize agent: {e}")
            return None
    
    def create_simulation(self, name, intersection_name=None, algorithm=None, parameters=None):
        """Create a new simulation"""
        intersection = self.db.get_intersection_by_name(
            intersection_name or self.config['default_intersection']
        )
        
        if not intersection:
            print(f"[ERROR] Intersection not found: {intersection_name}")
            return None
        
        intersection_id = intersection['id']
        
        algorithm = algorithm or self.config['default_algorithm']
        
        simulation_id = self.db.create_simulation(
            name=name,
            intersection_id=intersection_id,
            algorithm=algorithm,
            parameters=parameters
        )
        
        if simulation_id:
            print(f"[INFO] Created simulation: {name} (ID: {simulation_id})")
            self.current_simulation_id = simulation_id
            return simulation_id
        
        return None
    
    def run_simulation(self, simulation_id=None, steps=None, render=False):
        """Run a simulation"""
        if simulation_id is None:
            simulation_id = self.current_simulation_id
        
        if simulation_id is None:
            print("[ERROR] No simulation selected")
            return None
        
        sim_info = self.db.get_simulation_stats(simulation_id)
        if not sim_info:
            print(f"[ERROR] Simulation {simulation_id} not found")
            return None
        
        intersection_name = sim_info.get('intersection_name', 'JKUAT Main Gate')
        self.env = TrafficEnvironment(intersection_name)
        
        algorithm = sim_info.get('algorithm', 'dqn')
        parameters = sim_info.get('parameters', {})
        
        if isinstance(parameters, dict):
            if 'hour' in parameters:
                self.env.set_simulation_time(parameters['hour'])
        
        agent = None
        if algorithm == 'dqn' and DQN_AVAILABLE:
            state_size = len(self.env.get_state())
            action_size = 4  
            agent = self.initialize_agent(state_size, action_size)
        
        self.simulator = TrafficSimulator(self.env, agent, self.db)
        
        steps = steps or parameters.get('steps', self.config.get('default_steps', 1000))
        
        self.is_running = True
        self.is_paused = False
        
        print(f"[INFO] Starting simulation {simulation_id}")
        print(f"       Algorithm: {algorithm}")
        print(f"       Steps: {steps}")
        print(f"       Intersection: {intersection_name}")
        
        stats = self.simulator.run_simulation(
            steps=steps,
            algorithm=algorithm,
            render=render,
            simulation_id=simulation_id
        )
        
        self.db.complete_simulation(simulation_id, stats)
        
        self.db.add_comparison_result(simulation_id, algorithm, stats)
        
        self.is_running = False
        
        if self.config.get('save_plots', True):
            self.generate_plots(simulation_id)
        
        print(f"[INFO] Simulation {simulation_id} completed")
        return stats
    
    def generate_plots(self, simulation_id):
        """Generate and save plots for simulation"""
        try:
            plot_dir = self.config.get('plot_dir', 'plots')
            os.makedirs(plot_dir, exist_ok=True)
            
            if self.simulator:
                plot_path = os.path.join(plot_dir, f"simulation_{simulation_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                self.simulator.plot_results(save_path=plot_path)
            
            self._generate_analysis_plots(simulation_id, plot_dir)
            
        except Exception as e:
            print(f"[ERROR] Failed to generate plots: {e}")
    
    def _generate_analysis_plots(self, simulation_id, plot_dir):
        """Generate additional analysis plots from database data"""
        try:
            data_df = self.db.get_simulation_data(simulation_id, limit=1000)
            stats = self.db.get_simulation_stats(simulation_id)
            
            if data_df.empty:
                return
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Simulation Analysis: {stats.get("name", simulation_id)}', fontsize=16)
            
            axes[0, 0].plot(data_df['step'], data_df['north_queue'], label='North', alpha=0.7)
            axes[0, 0].plot(data_df['step'], data_df['south_queue'], label='South', alpha=0.7)
            axes[0, 0].plot(data_df['step'], data_df['east_queue'], label='East', alpha=0.7)
            axes[0, 0].plot(data_df['step'], data_df['west_queue'], label='West', alpha=0.7)
            axes[0, 0].set_title('Queue Lengths per Lane')
            axes[0, 0].set_xlabel('Step')
            axes[0, 0].set_ylabel('Queue Length')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].plot(data_df['step'], data_df['avg_wait_time'], 'r-', linewidth=2)
            axes[0, 1].fill_between(data_df['step'], data_df['avg_wait_time'], alpha=0.3)
            axes[0, 1].set_title('Average Waiting Time')
            axes[0, 1].set_xlabel('Step')
            axes[0, 1].set_ylabel('Seconds')
            axes[0, 1].grid(True, alpha=0.3)
            
            axes[1, 0].plot(data_df['step'], data_df['reward'], 'g-', linewidth=2)
            axes[1, 0].fill_between(data_df['step'], data_df['reward'], alpha=0.3, color='green')
            axes[1, 0].set_title('Rewards per Step')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Reward')
            axes[1, 0].grid(True, alpha=0.3)
            
            phase_map = {0: 'NS Green', 1: 'NS Yellow', 2: 'EW Green', 3: 'EW Yellow'}
            phases = [phase_map.get(p, 'Unknown') for p in data_df['current_phase']]
            
            from collections import Counter
            phase_counts = Counter(phases)
            
            axes[1, 1].bar(phase_counts.keys(), phase_counts.values(), 
                          color=['green', 'yellow', 'blue', 'orange'], alpha=0.7)
            axes[1, 1].set_title('Traffic Light Phase Distribution')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].tick_params(axis='x', rotation=45)
            axes[1, 1].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            analysis_plot_path = os.path.join(plot_dir, f"analysis_{simulation_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            plt.savefig(analysis_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"[INFO] Saved analysis plot to {analysis_plot_path}")
            
        except Exception as e:
            print(f"[ERROR] Failed to generate analysis plots: {e}")
    
    def compare_algorithms(self, simulation_id, algorithms=['dqn', 'fixed', 'random', 'adaptive'], 
                          steps=500, runs=3):
        """Compare different control algorithms"""
        print(f"[INFO] Starting algorithm comparison for simulation {simulation_id}")
        
        sim_info = self.db.get_simulation_stats(simulation_id)
        if not sim_info:
            print(f"[ERROR] Simulation {simulation_id} not found")
            return None
        
        intersection_name = sim_info.get('intersection_name', 'JKUAT Main Gate')
        self.env = TrafficEnvironment(intersection_name)
        
        self.simulator = TrafficSimulator(self.env, None, self.db)
        
        results = self.simulator.compare_algorithms(algorithms, steps, runs, simulation_id)
        
        for algorithm, stats in results.items():
            self.db.add_comparison_result(simulation_id, algorithm, stats)
        
        return results
    
    def get_simulation_status(self, simulation_id=None):
        """Get current simulation status"""
        if simulation_id is None:
            simulation_id = self.current_simulation_id
        
        if simulation_id is None:
            return {'status': 'no_simulation'}
        
        sim_info = self.db.get_simulation_stats(simulation_id)
        
        status = {
            'simulation_id': simulation_id,
            'name': sim_info.get('name'),
            'algorithm': sim_info.get('algorithm'),
            'status': sim_info.get('status', 'unknown'),
            'steps_completed': sim_info.get('total_steps', 0),
            'start_time': sim_info.get('start_time'),
            'end_time': sim_info.get('end_time'),
            'is_running': self.is_running,
            'is_paused': self.is_paused
        }
        
        return status
    
    def pause_simulation(self):
        """Pause current simulation"""
        if self.is_running and not self.is_paused:
            self.is_paused = True
            print("[INFO] Simulation paused")
            return True
        return False
    
    def resume_simulation(self):
        """Resume paused simulation"""
        if self.is_running and self.is_paused:
            self.is_paused = False
            print("[INFO] Simulation resumed")
            return True
        return False
    
    def stop_simulation(self):
        """Stop current simulation"""
        if self.is_running:
            self.is_running = False
            self.is_paused = False
            print("[INFO] Simulation stopped")
            return True
        return False
    
    def get_dashboard_stats(self):
        """Get dashboard statistics"""
        stats = self.db.get_database_stats()
        
        recent_sims = self.db.get_recent_simulations(limit=5)
        stats['recent_simulations'] = recent_sims.to_dict('records') if not recent_sims.empty else []
        
        intersections = self.db.get_intersections()
        traffic_levels = []
        
        if not intersections.empty:
            for _, intersection in intersections.iterrows():
                traffic = self.db.get_current_traffic_level(intersection['id'])
                traffic_levels.append({
                    'intersection': intersection['name'],
                    'traffic_level': traffic['traffic_level'],
                    'last_update': traffic['timestamp']
                })
        
        stats['current_traffic'] = traffic_levels
        
        return stats
    
    def export_data(self, simulation_id=None, format='csv'):
        """Export simulation data"""
        if simulation_id is None:
            files = self.db.export_all_simulations()
            return files
        else:
            filepath = self.db.export_simulation_to_csv(simulation_id)
            return [filepath] if filepath else []
    
    def backup_system(self):
        """Create a system backup"""
        backup_path = self.db.backup_database()
        
        if backup_path:
            print(f"[INFO] System backup created at {backup_path}")
            return backup_path
        return None
    
    def cleanup_old_data(self, days=30):
        """Clean up old data"""
        deleted = self.db.cleanup_old_data(days_to_keep=days)
        print(f"[INFO] Cleaned up {deleted} old records")
        return deleted
    
    def run_demo(self):
        """Run a demonstration simulation"""
        print("[INFO] Starting demonstration...")
        
        sim_id = self.create_simulation(
            name="Demo Simulation",
            intersection_name="JKUAT Main Gate",
            algorithm="dqn",
            parameters={
                "demo": True,
                "steps": 500,
                "render": False,
                "hour": 8  
            }
        )
        
        if sim_id:
            stats = self.run_simulation(sim_id, steps=500, render=False)
            
            if stats:
                print("\n" + "="*50)
                print("DEMO RESULTS:")
                print("="*50)
                print(f"Algorithm: {stats.get('algorithm')}")
                print(f"Total Reward: {stats.get('total_reward', 0):.2f}")
                print(f"Average Wait Time: {stats.get('avg_wait_time', 0):.1f}s")
                print(f"Maximum Wait Time: {stats.get('max_wait_time', 0):.1f}s")
                print(f"Vehicles Cleared: {stats.get('total_vehicles_cleared', 0)}")
                print(f"Phase Changes: {stats.get('phase_changes', 0)}")
                print("="*50)
            
            return stats
        
        return None
    
    def interactive_menu(self):
        """Interactive command-line menu"""
        while True:
            print("\n" + "="*50)
            print("TRAFFIC CONTROL SYSTEM")
            print("="*50)
            print("1. Create new simulation")
            print("2. Run simulation")
            print("3. Compare algorithms")
            print("4. View simulation status")
            print("5. Export data")
            print("6. View dashboard")
            print("7. Run demo")
            print("8. Backup system")
            print("9. Cleanup old data")
            print("0. Exit")
            print("-"*50)
            
            choice = input("Enter choice: ").strip()
            
            if choice == '1':
                self._menu_create_simulation()
            elif choice == '2':
                self._menu_run_simulation()
            elif choice == '3':
                self._menu_compare_algorithms()
            elif choice == '4':
                self._menu_view_status()
            elif choice == '5':
                self._menu_export_data()
            elif choice == '6':
                self._menu_dashboard()
            elif choice == '7':
                self.run_demo()
            elif choice == '8':
                self.backup_system()
            elif choice == '9':
                days = input("Days to keep (default: 30): ").strip()
                days = int(days) if days.isdigit() else 30
                self.cleanup_old_data(days)
            elif choice == '0':
                print("[INFO] Exiting...")
                break
            else:
                print("[ERROR] Invalid choice")
    
    def _menu_create_simulation(self):
        """Menu for creating simulation"""
        name = input("Simulation name: ").strip()
        
        intersections = self.db.get_intersections()
        print("\nAvailable intersections:")
        for _, row in intersections.iterrows():
            print(f"  {row['id']}. {row['name']} - {row['location']}")
        
        intersection_id = input("Intersection ID: ").strip()
        
        print("\nAvailable algorithms:")
        print("  1. DQN (AI)")
        print("  2. Fixed-time")
        print("  3. Random")
        print("  4. Adaptive")
        
        algo_choice = input("Algorithm choice (1-4): ").strip()
        algorithms = {1: 'dqn', 2: 'fixed', 3: 'random', 4: 'adaptive'}
        algorithm = algorithms.get(int(algo_choice), 'dqn')
        
        steps = input("Number of steps (default: 1000): ").strip()
        steps = int(steps) if steps.isdigit() else 1000
        
        hour = input("Simulation hour (0-23, default: 8): ").strip()
        hour = int(hour) if hour.isdigit() else 8
        
        sim_id = self.create_simulation(
            name=name,
            intersection_name=intersections.loc[intersections['id'] == int(intersection_id), 'name'].iloc[0] 
            if intersection_id.isdigit() else 'JKUAT Main Gate',
            algorithm=algorithm,
            parameters={'steps': steps, 'hour': hour}
        )
        
        if sim_id:
            print(f"[SUCCESS] Simulation created with ID: {sim_id}")
            self.current_simulation_id = sim_id
    
    def _menu_run_simulation(self):
        """Menu for running simulation"""
        if self.current_simulation_id:
            use_current = input(f"Run current simulation (ID: {self.current_simulation_id})? (y/n): ").lower()
            if use_current == 'y':
                sim_id = self.current_simulation_id
            else:
                sim_id = input("Enter simulation ID: ").strip()
        else:
            sim_id = input("Enter simulation ID: ").strip()
        
        if sim_id.isdigit():
            render = input("Render simulation? (y/n): ").lower() == 'y'
            steps = input("Steps (default: from simulation): ").strip()
            steps = int(steps) if steps.isdigit() else None
            
            stats = self.run_simulation(int(sim_id), steps=steps, render=render)
            if stats:
                print(f"[SUCCESS] Simulation completed")
        else:
            print("[ERROR] Invalid simulation ID")
    
    def _menu_compare_algorithms(self):
        """Menu for comparing algorithms"""
        if self.current_simulation_id:
            sim_id = self.current_simulation_id
        else:
            sim_id = input("Enter simulation ID: ").strip()
        
        if sim_id.isdigit():
            algorithms = input("Algorithms to compare (comma-separated, default: dqn,fixed,random,adaptive): ").strip()
            algorithms = [a.strip() for a in algorithms.split(',')] if algorithms else ['dqn', 'fixed', 'random', 'adaptive']
            
            steps = input("Steps per run (default: 500): ").strip()
            steps = int(steps) if steps.isdigit() else 500
            
            runs = input("Runs per algorithm (default: 3): ").strip()
            runs = int(runs) if runs.isdigit() else 3
            
            results = self.compare_algorithms(int(sim_id), algorithms, steps, runs)
            if results:
                print("[SUCCESS] Algorithm comparison completed")
        else:
            print("[ERROR] Invalid simulation ID")
    
    def _menu_view_status(self):
        """Menu for viewing simulation status"""
        status = self.get_simulation_status()
        print("\nCurrent Simulation Status:")
        print(json.dumps(status, indent=2, default=str))
    
    def _menu_export_data(self):
        """Menu for exporting data"""
        if self.current_simulation_id:
            export_current = input(f"Export current simulation (ID: {self.current_simulation_id})? (y/n): ").lower()
            if export_current == 'y':
                files = self.export_data(self.current_simulation_id)
            else:
                sim_id = input("Enter simulation ID (or 'all' for all): ").strip()
                if sim_id.lower() == 'all':
                    files = self.export_data(None)
                elif sim_id.isdigit():
                    files = self.export_data(int(sim_id))
                else:
                    print("[ERROR] Invalid input")
                    return
        else:
            sim_id = input("Enter simulation ID (or 'all' for all): ").strip()
            if sim_id.lower() == 'all':
                files = self.export_data(None)
            elif sim_id.isdigit():
                files = self.export_data(int(sim_id))
            else:
                print("[ERROR] Invalid input")
                return
        
        if files:
            print(f"[SUCCESS] Exported {len(files)} file(s):")
            for file in files:
                print(f"  - {file}")
        else:
            print("[ERROR] No data to export")
    
    def _menu_dashboard(self):
        """Menu for viewing dashboard"""
        stats = self.get_dashboard_stats()
        print("\n" + "="*50)
        print("SYSTEM DASHBOARD")
        print("="*50)
        
        print(f"\nDatabase Statistics:")
        print(f"  Total Simulations: {stats.get('simulations_count', 0)}")
        print(f"  Active Simulations: {stats.get('active_simulations', 0)}")
        print(f"  Total Records: {sum(stats.get(f'{t}_count', 0) for t in ['traffic_data', 'realtime_traffic', 'training_logs'])}")
        print(f"  Database Size: {stats.get('database_size_mb', 0):.2f} MB")
        
        if stats.get('recent_simulations'):
            print(f"\nRecent Simulations:")
            for sim in stats['recent_simulations'][:5]:
                print(f"  - {sim.get('name')} ({sim.get('algorithm')}): {sim.get('status')}")
        
        if stats.get('current_traffic'):
            print(f"\nCurrent Traffic Levels:")
            for traffic in stats['current_traffic']:
                level = traffic['traffic_level']
                if level == 'HIGH':
                    color = '🔴'
                elif level == 'MODERATE':
                    color = '🟡'
                elif level == 'LOW':
                    color = '🟢'
                else:
                    color = '⚪'
                
                print(f"  {color} {traffic['intersection']}: {level}")
        
        print("\n" + "="*50)
    
    def run_web_api(self, port=5000):
        """Run as web API server"""
        try:
            from flask import Flask, jsonify, request
            from flask_cors import CORS
            
            app = Flask(__name__)
            CORS(app)
            
            @app.route('/api/health', methods=['GET'])
            def health_check():
                return jsonify({'status': 'healthy', 'system': 'Traffic Control System'})
            
            @app.route('/api/simulations', methods=['GET'])
            def get_simulations():
                limit = request.args.get('limit', 10, type=int)
                offset = request.args.get('offset', 0, type=int)
                simulations = self.db.get_recent_simulations(limit=limit)
                return jsonify(simulations.to_dict('records'))
            
            @app.route('/api/simulations/<int:sim_id>', methods=['GET'])
            def get_simulation(sim_id):
                stats = self.db.get_simulation_stats(sim_id)
                if not stats:
                    return jsonify({'error': 'Simulation not found'}), 404
                return jsonify(stats)
            
            @app.route('/api/simulations/<int:sim_id>/data', methods=['GET'])
            def get_simulation_data(sim_id):
                limit = request.args.get('limit', 1000, type=int)
                data = self.db.get_simulation_data(sim_id, limit)
                return jsonify(data.to_dict('records'))
            
            @app.route('/api/simulations', methods=['POST'])
            def create_simulation():
                data = request.json
                if not data or 'name' not in data:
                    return jsonify({'error': 'Missing required fields'}), 400
                
                sim_id = self.create_simulation(
                    name=data.get('name'),
                    intersection_name=data.get('intersection'),
                    algorithm=data.get('algorithm', 'dqn'),
                    parameters=data.get('parameters')
                )
                
                if sim_id:
                    return jsonify({'simulation_id': sim_id, 'message': 'Simulation created successfully'})
                else:
                    return jsonify({'error': 'Failed to create simulation'}), 500
            
            @app.route('/api/simulations/<int:sim_id>/run', methods=['POST'])
            def run_simulation_api(sim_id):
                data = request.json or {}
                steps = data.get('steps')
                render = data.get('render', False)
                
                stats = self.run_simulation(sim_id, steps, render)
                if stats:
                    return jsonify(stats)
                else:
                    return jsonify({'error': 'Failed to run simulation'}), 500
            
            @app.route('/api/intersections', methods=['GET'])
            def get_intersections():
                intersections = self.db.get_intersections()
                return jsonify(intersections.to_dict('records'))
            
            @app.route('/api/dashboard', methods=['GET'])
            def get_dashboard():
                stats = self.get_dashboard_stats()
                return jsonify(stats)
            
            @app.route('/api/export/<int:sim_id>', methods=['GET'])
            def export_simulation(sim_id):
                files = self.export_data(sim_id)
                return jsonify({'files': files})
            
            @app.route('/api/backup', methods=['POST'])
            def backup():
                backup_path = self.backup_system()
                if backup_path:
                    return jsonify({'backup_path': backup_path, 'message': 'Backup created successfully'})
                else:
                    return jsonify({'error': 'Failed to create backup'}), 500
            
            @app.route('/api/cleanup', methods=['POST'])
            def cleanup():
                days = request.json.get('days', 30) if request.json else 30
                deleted = self.cleanup_old_data(days)
                return jsonify({'deleted_records': deleted, 'message': f'Cleaned up {deleted} records'})
            
            print(f"[INFO] Starting web API on port {port}")
            app.run(host='0.0.0.0', port=port, debug=False)
            
        except ImportError:
            print("[ERROR] Flask not installed. Install with: pip install flask flask-cors")
        except Exception as e:
            print(f"[ERROR] Failed to start web API: {e}")

def main():
    """Main function"""
    print("="*60)
    print("TRAFFIC CONTROL SYSTEM")
    print("="*60)
    print("Version: 1.0.0")
    print("Features: DQN AI Control, Real-time Simulation, Database Storage")
    print("="*60)
    
    system = TrafficControlSystem()
    
    import argparse
    parser = argparse.ArgumentParser(description='Traffic Control System')
    parser.add_argument('--mode', choices=['interactive', 'web', 'demo'], 
                       default='interactive', help='Run mode')
    parser.add_argument('--port', type=int, default=5000, help='Web API port')
    parser.add_argument('--simulate', type=int, help='Run simulation with given steps')
    parser.add_argument('--export', action='store_true', help='Export all data')
    
    args = parser.parse_args()
    
    if args.simulate:
        print(f"[INFO] Running quick simulation ({args.simulate} steps)...")
        system.run_demo()
    
    elif args.export:
        print("[INFO] Exporting all data...")
        files = system.export_data()
        print(f"[INFO] Exported {len(files)} files")
    
    elif args.mode == 'web':
        system.run_web_api(port=args.port)
    
    elif args.mode == 'demo':
        system.run_demo()
    
    else:
        system.interactive_menu()
    
    system.db.close()
    print("[INFO] System shutdown complete")

if __name__ == "__main__":
    main()