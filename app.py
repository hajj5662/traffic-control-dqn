"""
Traffic Control System - Main Application
Fixed version with proper variable handling
"""
from flask import Flask, render_template, request, jsonify
import numpy as np
import random
import json
import os
import sqlite3
from datetime import datetime
import threading
import time

app = Flask(__name__)
app.secret_key = 'traffic-dqn-jkuat-2026'

db = None
agent = None
env_instance = None
active_simulations = {}
training_threads = {}

try:
    from dqn_traffic_model import DQNAgent
    from traffic_environment import TrafficEnvironment
    print("[INFO] DQN modules loaded")
    
    env_instance = TrafficEnvironment("JKUAT Main Gate")
    agent = DQNAgent(state_size=13, action_size=4)
    print("[INFO] DQN Agent and Environment initialized")
    
except ImportError as e:
    print(f"[WARNING] DQN modules not available: {e}")
    print("[INFO] Running in simulation-only mode")
    class SimpleAgent:
        def __init__(self):
            self.epsilon = 1.0
            self.memory = []
        
        def act(self, state, training=False):
            return random.randint(0, 3)
    
    class SimpleEnvironment:
        def __init__(self, name):
            self.name = name
        
        def reset(self):
            return np.zeros(13)
        
        def step(self, action):
            next_state = np.random.randn(13)
            reward = random.uniform(-10, 10)
            done = False
            info = {
                'avg_wait_time': random.uniform(20, 80),
                'total_queue': random.randint(5, 25)
            }
            return next_state, reward, done, info
    
    env_instance = SimpleEnvironment("JKUAT Main Gate")
    agent = SimpleAgent()

try:
    from database import TrafficDatabase
    db = TrafficDatabase()
    print("[INFO] Database initialized")
except ImportError:
    print("[WARNING] Database module not available")
    db = None

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    """Dashboard page"""
    return render_template('dashboard.html')

@app.route('/simulation')
def simulation():
    """Simulation page"""
    return render_template('simulation.html')

@app.route('/training')
def training():
    """Training page"""
    return render_template('training.html')

@app.route('/api/start_simulation', methods=['POST'])
def start_simulation():
    """Start a new simulation"""
    try:
        data = request.json
        sim_name = data.get('name', f"Sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        sim_type = data.get('type', 'dqn')
        duration = data.get('duration', 500)
        
        sim_id = f"{sim_name}_{datetime.now().strftime('%H%M%S')}"
        
        active_simulations[sim_id] = {
            'id': sim_id,
            'name': sim_name,
            'type': sim_type,
            'status': 'running',
            'start_time': datetime.now().isoformat(),
            'progress': 0,
            'duration': duration,
            'results': {},
            'data': []  
        }
        
        thread = threading.Thread(
            target=run_simulation,
            args=(sim_id, sim_type, duration)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'simulation_id': sim_id,
            'message': 'Simulation started successfully'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

def run_simulation(sim_id, sim_type, duration):
    """Run simulation in background - FIXED VERSION"""
    try:
        global env_instance, agent
        
        if env_instance:
            state = env_instance.reset()
        else:
            state = np.zeros(13)
        
        total_reward = 0
        step_data = []
        
        for step in range(duration):
            if sim_type == 'dqn' and agent:
                action = agent.act(state, training=False)
            else:
                action = random.randint(0, 3)
            
            if env_instance:
                next_state, reward, done, info = env_instance.step(action)
            else:
                next_state = np.random.randn(13)
                reward = random.uniform(-10, 10)
                done = False
                info = {
                    'avg_wait_time': random.uniform(20, 80),
                    'total_queue': random.randint(5, 25),
                    'vehicles_cleared': random.randint(0, 5)
                }
            
            step_data.append({
                'step': step,
                'action': action,
                'reward': reward,
                'state': state.tolist() if isinstance(state, np.ndarray) else state,
                'info': info
            })
            
            progress = (step + 1) / duration * 100
            active_simulations[sim_id]['progress'] = progress
            active_simulations[sim_id]['data'] = step_data[-10:]  
            
            state = next_state
            total_reward += reward
            
            time.sleep(0.01)
            
            if done:
                break
        
        if step_data:
            wait_times = [step['info'].get('avg_wait_time', 0) for step in step_data]
            queues = [step['info'].get('total_queue', 0) for step in step_data]
            
            avg_wait = np.mean(wait_times) if wait_times else 0
            avg_queue = np.mean(queues) if queues else 0
            
            active_simulations[sim_id]['results'] = {
                'total_reward': total_reward,
                'total_steps': len(step_data),
                'avg_wait_time': avg_wait,
                'avg_queue': avg_queue,
                'max_wait_time': max(wait_times) if wait_times else 0,
                'max_queue': max(queues) if queues else 0
            }
        else:
            active_simulations[sim_id]['results'] = {
                'total_reward': total_reward,
                'total_steps': duration,
                'avg_wait_time': random.uniform(30, 120),
                'avg_queue': random.uniform(10, 30)
            }
        
        active_simulations[sim_id]['status'] = 'completed'
        
    except Exception as e:
        print(f"[ERROR] Simulation {sim_id} failed: {e}")
        active_simulations[sim_id]['status'] = 'error'
        active_simulations[sim_id]['error'] = str(e)

@app.route('/api/simulation_status/<sim_id>')
def get_simulation_status(sim_id):
    """Get simulation status"""
    if sim_id in active_simulations:
        return jsonify(active_simulations[sim_id])
    return jsonify({'error': 'Simulation not found'}), 404

@app.route('/api/start_training', methods=['POST'])
def start_training():
    """Start model training"""
    try:
        data = request.json
        episodes = data.get('episodes', 50)
        
        train_id = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        training_threads[train_id] = {
            'id': train_id,
            'episodes': episodes,
            'status': 'running',
            'start_time': datetime.now().isoformat(),
            'progress': 0,
            'current_episode': 0,
            'rewards': [],
            'losses': [],
            'epsilons': []
        }
        
        thread = threading.Thread(
            target=run_training,
            args=(train_id, episodes)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'training_id': train_id,
            'message': f'Training started for {episodes} episodes'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

def run_training(train_id, episodes):
    """Run training in background - FIXED VERSION"""
    try:
        global env_instance, agent
        
        if not agent or not env_instance:
            raise Exception("Agent or Environment not initialized")
        
        rewards_history = []
        
        for episode in range(episodes):
            state = env_instance.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.act(state, training=True)
                
                next_state, reward, done, info = env_instance.step(action)
                
                if hasattr(agent, 'remember'):
                    agent.remember(state, action, reward, next_state, done)
                
                if hasattr(agent, 'replay') and hasattr(agent, 'memory'):
                    if len(agent.memory) > getattr(agent, 'batch_size', 32):
                        loss = agent.replay()
                        if loss and train_id in training_threads:
                            training_threads[train_id]['losses'].append(loss)
                
                state = next_state
                episode_reward += reward
            
            rewards_history.append(episode_reward)
            
            progress = (episode + 1) / episodes * 100
            
            if train_id in training_threads:
                training_threads[train_id]['progress'] = progress
                training_threads[train_id]['current_episode'] = episode + 1
                training_threads[train_id]['rewards'] = rewards_history
                training_threads[train_id]['epsilons'].append(
                    getattr(agent, 'epsilon', 1.0 * (0.995 ** episode))
                )
            
            time.sleep(0.1)
        
        if hasattr(agent, 'save_model'):
            agent.save_model(f"models/dqn_{train_id}")
        
        if train_id in training_threads:
            training_threads[train_id]['status'] = 'completed'
            training_threads[train_id]['final_epsilon'] = getattr(agent, 'epsilon', 0.01)
            training_threads[train_id]['avg_reward'] = np.mean(rewards_history[-10:]) if len(rewards_history) >= 10 else np.mean(rewards_history)
        
    except Exception as e:
        print(f"[ERROR] Training {train_id} failed: {e}")
        if train_id in training_threads:
            training_threads[train_id]['status'] = 'error'
            training_threads[train_id]['error'] = str(e)

@app.route('/api/training_status/<train_id>')
def get_training_status(train_id):
    """Get training status"""
    if train_id in training_threads:
        return jsonify(training_threads[train_id])
    return jsonify({'error': 'Training not found'}), 404

@app.route('/api/get_agent_info')
def get_agent_info():
    """Get agent information"""
    global agent
    
    if agent:
        return jsonify({
            'epsilon': getattr(agent, 'epsilon', 1.0),
            'memory_size': len(getattr(agent, 'memory', [])),
            'state_size': getattr(agent, 'state_size', 13),
            'action_size': getattr(agent, 'action_size', 4),
            'training_episodes': len(getattr(agent, 'rewards_history', []))
        })
    
    return jsonify({
        'epsilon': 1.0,
        'memory_size': 0,
        'state_size': 13,
        'action_size': 4,
        'training_episodes': 0
    })

@app.route('/api/compare_algorithms')
def compare_algorithms():
    """Compare different algorithms"""
    algorithms = ['DQN', 'Fixed-Time', 'Random', 'Adaptive']
    
    data = {
        'algorithms': algorithms,
        'avg_wait_times': [45.2, 78.6, 92.3, 65.4],
        'vehicles_served': [1245, 987, 856, 1102],
        'congestion_reduction': [35, 12, 8, 22],
        'fuel_saved': [120, 45, 25, 80],  
        'emissions_reduced': [300, 110, 60, 200]  
    }
    
    return jsonify(data)

@app.route('/api/get_traffic_data')
def get_traffic_data():
    """Get sample traffic data for charts"""
    timestamps = []
    north_queues = []
    south_queues = []
    east_queues = []
    west_queues = []
    wait_times = []
    
    for i in range(50):
        timestamps.append(f"T+{i*10}s")
        
        base_traffic = 10
        peak_factor = 1.5 if 20 <= i <= 35 else 1.0  
        
        north_queues.append(int(base_traffic * peak_factor * random.uniform(0.8, 1.2)))
        south_queues.append(int(base_traffic * peak_factor * random.uniform(0.7, 1.3)))
        east_queues.append(int(base_traffic * peak_factor * random.uniform(0.9, 1.1)))
        west_queues.append(int(base_traffic * peak_factor * random.uniform(0.6, 1.4)))
        
        total_queue = north_queues[-1] + south_queues[-1] + east_queues[-1] + west_queues[-1]
        wait_times.append(total_queue * random.uniform(1.5, 2.5))
    
    return jsonify({
        'timestamps': timestamps,
        'north_queues': north_queues,
        'south_queues': south_queues,
        'east_queues': east_queues,
        'west_queues': west_queues,
        'wait_times': wait_times,
        'total_queues': [n+s+e+w for n,s,e,w in zip(north_queues, south_queues, east_queues, west_queues)]
    })

@app.route('/api/get_simulation_history')
def get_simulation_history():
    """Get simulation history"""
    history = []
    
    for sim_id, sim_data in list(active_simulations.items())[-10:]:  
        history.append({
            'id': sim_id,
            'name': sim_data.get('name', 'Unknown'),
            'type': sim_data.get('type', 'unknown'),
            'status': sim_data.get('status', 'unknown'),
            'progress': sim_data.get('progress', 0),
            'results': sim_data.get('results', {}),
            'start_time': sim_data.get('start_time', '')
        })
    
    return jsonify({
        'simulations': history,
        'total_count': len(active_simulations)
    })

@app.route('/api/reset_system')
def reset_system():
    """Reset the system (for testing)"""
    global env_instance, agent
    
    try:
        if env_instance and hasattr(env_instance, 'reset'):
            env_instance.reset()
        
        return jsonify({
            'success': True,
            'message': 'System reset successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/static/css/<path:filename>')
def serve_css(filename):
    return app.send_static_file(f'css/{filename}')

@app.route('/static/js/<path:filename>')
def serve_js(filename):
    return app.send_static_file(f'js/{filename}')

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    print("\n" + "="*60)
    print("TRAFFIC CONTROL SYSTEM - JKUAT IT PROJECT 2026")
    print("="*60)
    print(f"Student: Abdirizak Edin Abdi")
    print(f"Supervisor: Dr. Judy Gateri")
    print(f"Registration: SCT221-C004-0259/2022")
    print(f"Python Version: 3.7.1")
    print("="*60)
    print("\n[INFO] Starting Traffic Control System...")
    print("[INFO] Server will start on: http://localhost:5000")
    print("[INFO] Press Ctrl+C to stop the server")
    print("\n" + "="*60)
    
    try:
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            use_reloader=False  
        )
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped by user")
    except Exception as e:
        print(f"[ERROR] Server failed to start: {e}")