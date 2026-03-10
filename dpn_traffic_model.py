"""
Simple DQN Implementation for Python 3.7.1
No TensorFlow or PyTorch required
"""
import numpy as np
import random
import json
import os
from collections import deque
from datetime import datetime

class SimpleNeuralNetwork:
    """Simple neural network without external dependencies"""
    
    def __init__(self, input_size, output_size, hidden_layers=[64, 32]):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        
        self.weights = []
        self.biases = []
        
        layer_sizes = [input_size] + hidden_layers + [output_size]
        
        for i in range(len(layer_sizes) - 1):
            limit = np.sqrt(6 / (layer_sizes[i] + layer_sizes[i + 1]))
            self.weights.append(
                np.random.uniform(-limit, limit, (layer_sizes[i], layer_sizes[i + 1]))
            )
            self.biases.append(np.zeros(layer_sizes[i + 1]))
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def forward(self, x):
        """Forward pass"""
        activations = [x]
        
        for i in range(len(self.weights) - 1):
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            a = self.relu(z)
            activations.append(a)
        
        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        activations.append(z)
        
        return activations
    
    def predict(self, x):
        """Make prediction"""
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        
        activations = self.forward(x)
        return activations[-1]
    
    def train_on_batch(self, x, y, learning_rate=0.001):
        """Simple gradient descent training"""
        activations = self.forward(x)
        
        error = activations[-1] - y
        
        for i in range(len(self.weights)):
            grad = np.dot(activations[i].T, error) / len(x)
            self.weights[i] -= learning_rate * grad
            self.biases[i] -= learning_rate * np.mean(error, axis=0)
            
            if i < len(self.weights) - 1:
                error = np.dot(error, self.weights[i].T) * (activations[i + 1] > 0)
        
        return np.mean(error ** 2)
    
    def save(self, filepath):
        """Save model to file"""
        model_data = {
            'input_size': self.input_size,
            'output_size': self.output_size,
            'hidden_layers': self.hidden_layers,
            'weights': [w.tolist() for w in self.weights],
            'biases': [b.tolist() for b in self.biases]
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)
    
    @classmethod
    def load(cls, filepath):
        """Load model from file"""
        with open(filepath, 'r') as f:
            model_data = json.load(f)
        
        model = cls(
            model_data['input_size'],
            model_data['output_size'],
            model_data['hidden_layers']
        )
        
        model.weights = [np.array(w) for w in model_data['weights']]
        model.biases = [np.array(b) for b in model_data['biases']]
        
        return model

class DQNAgent:
    """DQN Agent for Traffic Control"""
    
    def __init__(self, state_size=13, action_size=4):
        self.state_size = state_size
        self.action_size = action_size
        
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.batch_size = 32
        self.memory_size = 2000
        
        self.memory = deque(maxlen=self.memory_size)
        
        self.model = SimpleNeuralNetwork(state_size, action_size, [128, 64])
        self.target_model = SimpleNeuralNetwork(state_size, action_size, [128, 64])
        self.update_target_model()
        
        self.rewards_history = []
        self.loss_history = []
        
        print(f"[INFO] DQN Agent created")
        print(f"       State size: {state_size}")
        print(f"       Action size: {action_size}")
    
    def update_target_model(self):
        """Copy weights to target model"""
        self.target_model.weights = [w.copy() for w in self.model.weights]
        self.target_model.biases = [b.copy() for b in self.model.biases]
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, training=True):
        """Choose action"""
        if training and random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        q_values = self.model.predict(state)
        return np.argmax(q_values[0])
    
    def replay(self):
        """Train on replay memory"""
        if len(self.memory) < self.batch_size:
            return 0
        
        batch = random.sample(self.memory, self.batch_size)
        
        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        dones = np.array([exp[4] for exp in batch])
        
        current_q = self.model.predict(states)
        next_q = self.target_model.predict(next_states)
        
        for i in range(len(batch)):
            if dones[i]:
                target = rewards[i]
            else:
                target = rewards[i] + self.gamma * np.max(next_q[i])
            
            current_q[i][actions[i]] = target
        
        loss = self.model.train_on_batch(states, current_q, self.learning_rate)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.loss_history.append(loss)
        return loss
    
    def train(self, env, episodes=50):
        """Train agent"""
        print(f"[INFO] Training for {episodes} episodes")
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = self.act(state, training=True)
                next_state, reward, done, info = env.step(action)
                
                self.remember(state, action, reward, next_state, done)
                
                if len(self.memory) > self.batch_size:
                    self.replay()
                
                state = next_state
                total_reward += reward
            
            self.rewards_history.append(total_reward)
            
            if (episode + 1) % 10 == 0:
                print(f"[INFO] Episode {episode + 1}: Reward = {total_reward:.2f}, Epsilon = {self.epsilon:.3f}")
        
        print("[INFO] Training completed")
        return self.rewards_history
    
    def save_model(self, filepath):
        """Save model"""
        self.model.save(filepath)
        print(f"[INFO] Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model"""
        self.model = SimpleNeuralNetwork.load(filepath)
        self.update_target_model()
        print(f"[INFO] Model loaded from {filepath}")