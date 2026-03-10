"""
Traffic Simulator for testing and visualization
"""
import numpy as np
import random
import time
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import seaborn as sns

class TrafficSimulator:
    """Traffic simulator with visualization capabilities"""
    
    def __init__(self, env, agent=None, db=None):
        self.env = env
        self.agent = agent
        self.db = db
        self.history = []
        
        self.fig = None
        self.axs = None
        
        print("[INFO] Traffic Simulator initialized")
    
    def run_simulation(self, steps=500, algorithm='dqn', render=False, simulation_id=None):
        """Run simulation with specified algorithm"""
        print(f"[INFO] Starting simulation with {algorithm} algorithm")
        print(f"       Steps: {steps}")
        print(f"       Render: {render}")
        
        state = self.env.reset()
        total_reward = 0
        self.history = []
        
        for step in range(steps):
            if algorithm == 'dqn' and self.agent:
                action = self.agent.act(state, training=False)
            elif algorithm == 'fixed':
                action = (step // 30) % 4
            elif algorithm == 'random':
                action = random.randint(0, 3)
            elif algorithm == 'adaptive':
                action = self._adaptive_control(state)
            else:
                action = random.randint(0, 3)
            
            next_state, reward, done, info = self.env.step(action)
            
            record = {
                'step': step,
                'action': action,
                'reward': reward,
                'state': state.copy() if hasattr(state, 'copy') else state,
                'info': info.copy() if hasattr(info, 'copy') else info
            }
            self.history.append(record)
            
            if self.db and simulation_id:
                traffic_state = self._state_to_traffic_data(state, info)
                self.db.log_traffic_data(simulation_id, step, traffic_state, action, reward)
            
            state = next_state
            total_reward += reward
            
            if render and step % 10 == 0:
                self.env.render()
                time.sleep(0.1)
            
            if done:
                break
        
        stats = self._calculate_statistics()
        stats['total_reward'] = total_reward
        stats['algorithm'] = algorithm
        stats['steps'] = len(self.history)
        
        print(f"\n[INFO] Simulation completed")
        print(f"       Total reward: {total_reward:.2f}")
        print(f"       Steps: {len(self.history)}")
        print(f"       Average wait time: {stats['avg_wait_time']:.1f}s")
        print(f"       Maximum wait time: {stats['max_wait_time']:.1f}s")
        print(f"       Total vehicles cleared: {stats['total_vehicles_cleared']}")
        
        return stats
    
    def _adaptive_control(self, state):
        """Simple adaptive control based on queue lengths"""
        if isinstance(state, np.ndarray):
            queues = state[:4]
        elif isinstance(state, dict):
            queues = [state.get('north_queue', 0), state.get('south_queue', 0), 
                     state.get('east_queue', 0), state.get('west_queue', 0)]
        else:
            return random.randint(0, 3)
        
        ns_queue = queues[0] + queues[1]
        
        ew_queue = queues[2] + queues[3]
        
        if ew_queue > ns_queue * 1.5:  
            return 2  
        elif ns_queue > ew_queue * 1.5:  
            return 0  
        else:
            current_phase = self.env.current_phase if hasattr(self.env, 'current_phase') else 0
            if current_phase in [0, 1]:  
                return 0 if ns_queue > 0 else 2
            else: 
                return 2 if ew_queue > 0 else 0
    
    def _calculate_statistics(self):
        """Calculate statistics from simulation history"""
        if not self.history:
            return {}
        
        wait_times = []
        queues = []
        rewards = []
        vehicles_cleared = []
        
        for record in self.history:
            info = record['info']
            if isinstance(info, dict):
                wait_times.append(info.get('avg_wait_time', 0))
                queues.append(info.get('total_queue', 0))
                vehicles_cleared.append(info.get('vehicles_cleared', 0))
            rewards.append(record['reward'])
        
        if not wait_times:
            wait_times = [0] * len(self.history)
        if not queues:
            queues = [0] * len(self.history)
        if not vehicles_cleared:
            vehicles_cleared = [0] * len(self.history)
        
        return {
            'avg_wait_time': np.mean(wait_times) if wait_times else 0,
            'max_wait_time': np.max(wait_times) if wait_times else 0,
            'avg_queue': np.mean(queues) if queues else 0,
            'max_queue': np.max(queues) if queues else 0,
            'avg_reward': np.mean(rewards) if rewards else 0,
            'total_vehicles_cleared': sum(vehicles_cleared),
            'phase_changes': len([1 for i in range(1, len(self.history)) 
                                 if self.history[i]['action'] != self.history[i-1]['action']])
        }
    
    def _state_to_traffic_data(self, state, info):
        """Convert state and info to traffic data format"""
        if isinstance(info, dict):
            return {
                'north_queue': info.get('queues', {}).get('north', 0),
                'south_queue': info.get('queues', {}).get('south', 0),
                'east_queue': info.get('queues', {}).get('east', 0),
                'west_queue': info.get('queues', {}).get('west', 0),
                'avg_wait_time': info.get('avg_wait_time', 0),
                'total_queue': info.get('total_queue', 0),
                'current_phase': info.get('current_phase', 0),
                'phase_duration': info.get('phase_duration', 0)
            }
        elif isinstance(state, np.ndarray) and len(state) >= 8:
            return {
                'north_queue': int(state[0] * 20),
                'south_queue': int(state[1] * 20),
                'east_queue': int(state[2] * 20),
                'west_queue': int(state[3] * 20),
                'avg_wait_time': float((state[4] + state[5] + state[6] + state[7]) / 4 * 300),
                'total_queue': int((state[0] + state[1] + state[2] + state[3]) * 20),
                'current_phase': np.argmax(state[8:12]) if len(state) >= 12 else 0,
                'phase_duration': int(state[12] * 60) if len(state) >= 13 else 0
            }
        else:
            return {
                'north_queue': random.randint(0, 10),
                'south_queue': random.randint(0, 10),
                'east_queue': random.randint(0, 10),
                'west_queue': random.randint(0, 10),
                'avg_wait_time': random.uniform(0, 30),
                'total_queue': random.randint(0, 40),
                'current_phase': random.randint(0, 3),
                'phase_duration': random.randint(0, 60)
            }
    
    def plot_results(self, save_path=None):
        """Plot simulation results"""
        if not self.history:
            print("[WARNING] No simulation data to plot")
            return
        
        self.fig, self.axs = plt.subplots(3, 2, figsize=(15, 12))
        self.fig.suptitle('Traffic Simulation Results', fontsize=16, fontweight='bold')
        
        steps = [record['step'] for record in self.history]
        actions = [record['action'] for record in self.history]
        
        wait_times = []
        queues = []
        rewards = [record['reward'] for record in self.history]
        
        north_queues = []
        south_queues = []
        east_queues = []
        west_queues = []
        
        for record in self.history:
            info = record['info']
            if isinstance(info, dict):
                wait_times.append(info.get('avg_wait_time', 0))
                queues.append(info.get('total_queue', 0))
                north_queues.append(info.get('queues', {}).get('north', 0))
                south_queues.append(info.get('queues', {}).get('south', 0))
                east_queues.append(info.get('queues', {}).get('east', 0))
                west_queues.append(info.get('queues', {}).get('west', 0))
            else:
                wait_times.append(0)
                queues.append(0)
                north_queues.append(0)
                south_queues.append(0)
                east_queues.append(0)
                west_queues.append(0)
        
        self.axs[0, 0].plot(steps, wait_times, 'b-', linewidth=2, alpha=0.7)
        self.axs[0, 0].fill_between(steps, wait_times, alpha=0.3)
        self.axs[0, 0].set_title('Average Waiting Time', fontweight='bold')
        self.axs[0, 0].set_xlabel('Step')
        self.axs[0, 0].set_ylabel('Seconds')
        self.axs[0, 0].grid(True, alpha=0.3)
        avg_wait = np.mean(wait_times) if wait_times else 0
        self.axs[0, 0].axhline(y=avg_wait, color='r', linestyle='--', 
                              label=f'Avg: {avg_wait:.1f}s')
        self.axs[0, 0].legend()
        
        self.axs[0, 1].plot(steps, queues, 'r-', linewidth=2, alpha=0.7)
        self.axs[0, 1].fill_between(steps, queues, alpha=0.3, color='red')
        self.axs[0, 1].set_title('Total Queue Length', fontweight='bold')
        self.axs[0, 1].set_xlabel('Step')
        self.axs[0, 1].set_ylabel('Number of Vehicles')
        self.axs[0, 1].grid(True, alpha=0.3)
        avg_queue = np.mean(queues) if queues else 0
        self.axs[0, 1].axhline(y=avg_queue, color='b', linestyle='--',
                              label=f'Avg: {avg_queue:.1f}')
        self.axs[0, 1].legend()
        
        self.axs[1, 0].plot(steps, north_queues, 'g-', label='North', alpha=0.7)
        self.axs[1, 0].plot(steps, south_queues, 'b-', label='South', alpha=0.7)
        self.axs[1, 0].plot(steps, east_queues, 'r-', label='East', alpha=0.7)
        self.axs[1, 0].plot(steps, west_queues, 'orange', label='West', alpha=0.7)
        self.axs[1, 0].set_title('Lane-wise Queue Lengths', fontweight='bold')
        self.axs[1, 0].set_xlabel('Step')
        self.axs[1, 0].set_ylabel('Number of Vehicles')
        self.axs[1, 0].grid(True, alpha=0.3)
        self.axs[1, 0].legend()
        
        self.axs[1, 1].plot(steps, rewards, 'g-', linewidth=2, alpha=0.7)
        self.axs[1, 1].fill_between(steps, rewards, alpha=0.3, color='green')
        self.axs[1, 1].set_title('Rewards per Step', fontweight='bold')
        self.axs[1, 1].set_xlabel('Step')
        self.axs[1, 1].set_ylabel('Reward')
        self.axs[1, 1].grid(True, alpha=0.3)
        avg_reward = np.mean(rewards) if rewards else 0
        self.axs[1, 1].axhline(y=avg_reward, color='r', linestyle='--',
                              label=f'Avg: {avg_reward:.2f}')
        self.axs[1, 1].legend()
        
        phase_names = ['NS Green', 'NS Yellow', 'EW Green', 'EW Yellow']
        phase_counts = [actions.count(i) for i in range(4)]
        
        colors = ['green', 'yellow', 'blue', 'orange']
        bars = self.axs[2, 0].bar(phase_names, phase_counts, color=colors, alpha=0.7)
        self.axs[2, 0].set_title('Signal Phase Distribution', fontweight='bold')
        self.axs[2, 0].set_ylabel('Number of Steps')
        self.axs[2, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, count in zip(bars, phase_counts):
            height = bar.get_height()
            percentage = (count/len(actions)*100) if actions else 0
            self.axs[2, 0].text(bar.get_x() + bar.get_width()/2., height,
                               f'{count}\n({percentage:.1f}%)',
                               ha='center', va='bottom')
        
        stats = self._calculate_statistics()
        
        summary_text = f"""
        Simulation Summary:
        -------------------
        Total Steps: {len(self.history)}
        Total Reward: {sum(rewards):.2f}
        Average Reward: {stats['avg_reward']:.2f}
        
        Waiting Time:
          Average: {stats['avg_wait_time']:.1f}s
          Maximum: {stats['max_wait_time']:.1f}s
        
        Queue Length:
          Average: {stats['avg_queue']:.1f}
          Maximum: {stats['max_queue']:.0f}
        
        Vehicles Cleared: {stats['total_vehicles_cleared']}
        Phase Changes: {stats['phase_changes']}
        """
        
        self.axs[2, 1].text(0.1, 0.95, summary_text, fontsize=10, 
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        self.axs[2, 1].set_title('Performance Summary', fontweight='bold')
        self.axs[2, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Plot saved to {save_path}")
        
        plt.show()
    
    def compare_algorithms(self, algorithms=['dqn', 'fixed', 'random', 'adaptive'], 
                          steps=500, runs=3, simulation_id=None):
        """Compare different control algorithms"""
        print(f"[INFO] Comparing algorithms: {algorithms}")
        print(f"       Steps per run: {steps}")
        print(f"       Runs per algorithm: {runs}")
        
        results = {}
        
        for algorithm in algorithms:
            print(f"\n[INFO] Testing {algorithm} algorithm")
            
            algorithm_results = []
            for run in range(runs):
                print(f"       Run {run + 1}/{runs}...", end='')
                
                stats = self.run_simulation(steps=steps, algorithm=algorithm, 
                                           render=False, simulation_id=simulation_id)
                algorithm_results.append(stats)
                
                print(f" Done. Avg wait: {stats['avg_wait_time']:.1f}s")
            
            avg_stats = {}
            for key in algorithm_results[0].keys():
                if key != 'algorithm':
                    values = [r[key] for r in algorithm_results]
                    avg_stats[key] = np.mean(values)
                    avg_stats[f'{key}_std'] = np.std(values)
            
            avg_stats['algorithm'] = algorithm
            results[algorithm] = avg_stats
        
        self._plot_algorithm_comparison(results)
        
        return results
    
    def _plot_algorithm_comparison(self, results):
        """Plot algorithm comparison results"""
        algorithms = list(results.keys())
        
        avg_wait_times = [results[alg]['avg_wait_time'] for alg in algorithms]
        avg_wait_stds = [results[alg]['avg_wait_time_std'] for alg in algorithms]
        avg_queues = [results[alg]['avg_queue'] for alg in algorithms]
        avg_rewards = [results[alg]['avg_reward'] for alg in algorithms]
        vehicles_cleared = [results[alg]['total_vehicles_cleared'] for alg in algorithms]
        
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Algorithm Comparison Results', fontsize=16, fontweight='bold')
        
        bars1 = axs[0, 0].bar(algorithms, avg_wait_times, yerr=avg_wait_stds,
                             capsize=5, alpha=0.7,
                             color=['green', 'blue', 'red', 'orange'])
        axs[0, 0].set_title('Average Waiting Time', fontweight='bold')
        axs[0, 0].set_ylabel('Seconds')
        axs[0, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars1, avg_wait_times):
            height = bar.get_height()
            axs[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                          f'{value:.1f}s', ha='center', va='bottom')
        
        bars2 = axs[0, 1].bar(algorithms, avg_queues, alpha=0.7,
                             color=['green', 'blue', 'red', 'orange'])
        axs[0, 1].set_title('Average Queue Length', fontweight='bold')
        axs[0, 1].set_ylabel('Number of Vehicles')
        axs[0, 1].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars2, avg_queues):
            height = bar.get_height()
            axs[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                          f'{value:.1f}', ha='center', va='bottom')
        
        bars3 = axs[1, 0].bar(algorithms, avg_rewards, alpha=0.7,
                             color=['green', 'blue', 'red', 'orange'])
        axs[1, 0].set_title('Average Reward', fontweight='bold')
        axs[1, 0].set_ylabel('Reward')
        axs[1, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars3, avg_rewards):
            height = bar.get_height()
            axs[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                          f'{value:.2f}', ha='center', va='bottom')
        
        bars4 = axs[1, 1].bar(algorithms, vehicles_cleared, alpha=0.7,
                             color=['green', 'blue', 'red', 'orange'])
        axs[1, 1].set_title('Total Vehicles Cleared', fontweight='bold')
        axs[1, 1].set_ylabel('Number of Vehicles')
        axs[1, 1].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars4, vehicles_cleared):
            height = bar.get_height()
            axs[1, 1].text(bar.get_x() + bar.get_width()/2., height + 2,
                          f'{value:.0f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*80)
        print("ALGORITHM COMPARISON SUMMARY")
        print("="*80)
        print(f"{'Algorithm':<12} {'Avg Wait':<12} {'Avg Queue':<12} {'Avg Reward':<12} {'Vehicles':<12}")
        print("-"*80)
        
        for algorithm in algorithms:
            stats = results[algorithm]
            print(f"{algorithm:<12} {stats['avg_wait_time']:<11.1f}s "
                  f"{stats['avg_queue']:<11.1f} {stats['avg_reward']:<11.2f} "
                  f"{stats['total_vehicles_cleared']:<11.0f}")
        
        print("="*80)
        
        best_wait = min(results.items(), key=lambda x: x[1]['avg_wait_time'])
        best_queue = min(results.items(), key=lambda x: x[1]['avg_queue'])
        best_reward = max(results.items(), key=lambda x: x[1]['avg_reward'])
        best_vehicles = max(results.items(), key=lambda x: x[1]['total_vehicles_cleared'])
        
        print(f"\nBest Average Wait Time: {best_wait[0]} ({best_wait[1]['avg_wait_time']:.1f}s)")
        print(f"Best Average Queue: {best_queue[0]} ({best_queue[1]['avg_queue']:.1f} vehicles)")
        print(f"Best Average Reward: {best_reward[0]} ({best_reward[1]['avg_reward']:.2f})")
        print(f"Most Vehicles Cleared: {best_vehicles[0]} ({best_vehicles[1]['total_vehicles_cleared']:.0f} vehicles)")