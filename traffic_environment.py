"""
Traffic Simulation Environment
Simulates a 4-way intersection with realistic traffic patterns
"""
import numpy as np
import random
from datetime import datetime
import time

class TrafficEnvironment:
    """Traffic simulation environment for DQN training"""
    
    def __init__(self, intersection_name="JKUAT Main Gate"):
        self.intersection_name = intersection_name
        
        self.lanes = {
            'north': {'queue': 0, 'waiting_times': [], 'direction': 'southbound'},
            'south': {'queue': 0, 'waiting_times': [], 'direction': 'northbound'},
            'east': {'queue': 0, 'waiting_times': [], 'direction': 'westbound'},
            'west': {'queue': 0, 'waiting_times': [], 'direction': 'eastbound'}
        }
        
        self.phases = [
            {'id': 0, 'name': 'NS_GREEN', 'green': ['north', 'south'], 'yellow': [], 'red': ['east', 'west']},
            {'id': 1, 'name': 'NS_YELLOW', 'green': [], 'yellow': ['north', 'south'], 'red': ['east', 'west']},
            {'id': 2, 'name': 'EW_GREEN', 'green': ['east', 'west'], 'yellow': [], 'red': ['north', 'south']},
            {'id': 3, 'name': 'EW_YELLOW', 'green': [], 'yellow': ['east', 'west'], 'red': ['north', 'south']}
        ]
        
        self.current_phase = 0
        self.phase_duration = 0
        self.min_green_time = 10
        self.max_green_time = 60
        self.yellow_time = 3
        
        self.step_count = 0
        self.total_waiting_time = 0
        self.total_vehicles = 0
        self.vehicles_cleared = 0
        
        self.peak_hours = [
            (7, 10),    
            (16, 19)    
        ]
        
        self.normal_traffic_rate = 0.3
        self.peak_traffic_rate = 0.6
        self.night_traffic_rate = 0.1
        
        self.emergency_probability = 0.01
        
        self.simulation_hour = 8 
        
        print(f"[INFO] Traffic Environment initialized: {intersection_name}")
    
    def reset(self):
        """Reset environment to initial state"""
        for lane in self.lanes:
            initial_queue = random.randint(0, 5)
            self.lanes[lane]['queue'] = initial_queue
            self.lanes[lane]['waiting_times'] = [random.randint(0, 30) for _ in range(initial_queue)]
        
        self.current_phase = 0
        self.phase_duration = 0
        self.step_count = 0
        self.total_waiting_time = 0
        self.total_vehicles = sum(self.lanes[l]['queue'] for l in self.lanes)
        self.vehicles_cleared = 0
        
        print(f"[INFO] Environment reset")
        print(f"       Initial queues: {self.get_queue_lengths()}")
        
        return self.get_state()
    
    def get_state(self):
        """Get current state representation for DQN"""
        state = []
        
        max_queue = 20 
        for lane in ['north', 'south', 'east', 'west']:
            normalized_queue = min(self.lanes[lane]['queue'] / max_queue, 1.0)
            state.append(normalized_queue)
        
        max_wait = 300  
        for lane in ['north', 'south', 'east', 'west']:
            if self.lanes[lane]['waiting_times']:
                avg_wait = np.mean(self.lanes[lane]['waiting_times'])
                normalized_wait = min(avg_wait / max_wait, 1.0)
            else:
                normalized_wait = 0.0
            state.append(normalized_wait)
        
        phase_encoding = [0, 0, 0, 0]
        phase_encoding[self.current_phase] = 1
        state.extend(phase_encoding)
        
        normalized_duration = min(self.phase_duration / self.max_green_time, 1.0)
        state.append(normalized_duration)
        
        hour = getattr(self, 'simulation_hour', datetime.now().hour)
        is_peak_hour = any(start <= hour <= end for start, end in self.peak_hours)
        state.append(1.0 if is_peak_hour else 0.0)
        
        has_emergency = random.random() < self.emergency_probability
        state.append(1.0 if has_emergency else 0.0)
        
        state_array = np.array(state, dtype=np.float32)
        
        return state_array
    
    def step(self, action):
        """Execute action and return next state, reward, done"""
        self.step_count += 1
        
        previous_queues = self.get_queue_lengths()
        previous_waiting_time = self.get_total_waiting_time()
        
        if action != self.current_phase:
            self.current_phase = action
            self.phase_duration = 0
        else:
            self.phase_duration += 1
        
        self._generate_new_vehicles()
        
        vehicles_cleared = self._process_current_phase()
        self.vehicles_cleared += vehicles_cleared
        
        self._update_waiting_times()
        
        reward = self._calculate_reward(
            previous_queues, 
            previous_waiting_time, 
            vehicles_cleared
        )
        
        done = self.step_count >= 1000
        
        next_state = self.get_state()
        
        info = {
            'step': self.step_count,
            'current_phase': self.current_phase,
            'phase_name': self.phases[self.current_phase]['name'],
            'phase_duration': self.phase_duration,
            'queues': self.get_queue_lengths(),
            'total_queue': sum(self.lanes[l]['queue'] for l in self.lanes),
            'avg_wait_time': self.get_average_waiting_time(),
            'total_waiting_time': self.get_total_waiting_time(),
            'vehicles_cleared': vehicles_cleared,
            'total_vehicles_cleared': self.vehicles_cleared,
            'reward': reward
        }
        
        return next_state, reward, done, info
    
    def _generate_new_vehicles(self):
        """Generate new vehicles based on traffic patterns"""
        hour = getattr(self, 'simulation_hour', datetime.now().hour)
        
        if any(start <= hour <= end for start, end in self.peak_hours):
            arrival_rate = self.peak_traffic_rate
        elif 22 <= hour or hour <= 5:  
            arrival_rate = self.night_traffic_rate
        else:
            arrival_rate = self.normal_traffic_rate
        
        for lane in self.lanes:
            if random.random() < arrival_rate:
                if self.lanes[lane]['queue'] < 20: 
                    self.lanes[lane]['queue'] += 1
                    self.lanes[lane]['waiting_times'].append(0)
                    self.total_vehicles += 1
    
    def _process_current_phase(self):
        """Process vehicles in the current green phase"""
        cleared_vehicles = 0
        
        current_phase_info = self.phases[self.current_phase]
        
        if 'GREEN' in current_phase_info['name']:
            for lane in current_phase_info['green']:
                cleared = self._clear_lane(lane)
                cleared_vehicles += cleared
        
        return cleared_vehicles
    
    def _clear_lane(self, lane):
        """Clear vehicles from a lane"""
        cleared = 0
        
        if self.lanes[lane]['queue'] > 0:
            clearance_rate = min(3, 1 + (self.phase_duration // 5))
            max_clear = min(clearance_rate, self.lanes[lane]['queue'])
            
            for _ in range(max_clear):
                if self.lanes[lane]['waiting_times']:
                    wait_time = self.lanes[lane]['waiting_times'].pop(0)
                    self.total_waiting_time += wait_time
                    cleared += 1
            
            self.lanes[lane]['queue'] -= cleared
        
        return cleared
    
    def _update_waiting_times(self):
        """Increase waiting time for all waiting vehicles"""
        for lane in self.lanes:
            self.lanes[lane]['waiting_times'] = [t + 1 for t in self.lanes[lane]['waiting_times']]
    
    def _calculate_reward(self, previous_queues, previous_waiting_time, vehicles_cleared):
        """Calculate reward based on traffic optimization"""
        reward = 0.0
        
        reward += vehicles_cleared * 2.0
        
        current_queues = self.get_queue_lengths()
        queue_change = sum(current_queues.values()) - sum(previous_queues.values())
        if queue_change > 0:
            reward -= queue_change * 0.5
        
        current_waiting = self.get_total_waiting_time()
        waiting_change = current_waiting - previous_waiting_time
        if waiting_change < 0:  
            reward += abs(waiting_change) * 0.01
        
        if self.phase_duration > self.max_green_time:
            reward -= 1.0
        
        if self.phase_duration < self.min_green_time:
            reward -= 0.5
        
        if vehicles_cleared >= 5:
            reward += 5.0
        
        if random.random() < self.emergency_probability:
            for lane in self.lanes:
                if self.lanes[lane]['queue'] > 10:  
                    reward -= 10.0
                    break
        
        queue_std = np.std(list(current_queues.values()))
        if queue_std > 5:  
            reward -= queue_std * 0.1
        
        return reward
    
    def get_queue_lengths(self):
        """Get current queue lengths for all lanes"""
        return {lane: self.lanes[lane]['queue'] for lane in self.lanes}
    
    def get_average_waiting_time(self):
        """Calculate average waiting time across all lanes"""
        all_waiting_times = []
        for lane in self.lanes:
            all_waiting_times.extend(self.lanes[lane]['waiting_times'])
        
        if all_waiting_times:
            return np.mean(all_waiting_times)
        return 0.0
    
    def get_total_waiting_time(self):
        """Calculate total waiting time across all vehicles"""
        total = 0
        for lane in self.lanes:
            total += sum(self.lanes[lane]['waiting_times'])
        return total
    
    def render(self):
        """Render current state (text-based)"""
        print(f"\nStep: {self.step_count}")
        print(f"Phase: {self.phases[self.current_phase]['name']} (Duration: {self.phase_duration})")
        print("-" * 40)
        
        for lane in ['north', 'south', 'east', 'west']:
            queue = self.lanes[lane]['queue']
            avg_wait = np.mean(self.lanes[lane]['waiting_times']) if self.lanes[lane]['waiting_times'] else 0
            print(f"{lane.upper():6}: {queue:2d} vehicles | Avg wait: {avg_wait:5.1f}s")
        
        print("-" * 40)
        total_queue = sum(self.lanes[l]['queue'] for l in self.lanes)
        total_wait = self.get_total_waiting_time()
        print(f"Total: {total_queue:2d} vehicles | Total wait: {total_wait:5.0f}s")
    
    def get_statistics(self):
        """Get current environment statistics"""
        return {
            'step': self.step_count,
            'current_phase': self.current_phase,
            'phase_name': self.phases[self.current_phase]['name'],
            'phase_duration': self.phase_duration,
            'queues': self.get_queue_lengths(),
            'total_queue': sum(self.lanes[l]['queue'] for l in self.lanes),
            'avg_wait_time': self.get_average_waiting_time(),
            'total_waiting_time': self.get_total_waiting_time(),
            'total_vehicles': self.total_vehicles,
            'vehicles_cleared': self.vehicles_cleared,
            'cleared_percentage': (self.vehicles_cleared / self.total_vehicles * 100) if self.total_vehicles > 0 else 0
        }
    
    def set_simulation_time(self, hour):
        """Set the simulation hour for traffic pattern generation"""
        self.simulation_hour = hour
        print(f"[INFO] Simulation time set to {hour}:00")