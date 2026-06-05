# project_prometheus/src/agents/composition_agent.py

import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

class QNetwork(nn.Module):
    """The neural network that will estimate Q-values for our agent."""
    
    # --- MODIFIED: __init__ now takes action_size as a parameter ---
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            # --- MODIFIED: The output layer now correctly has `action_size` neurons ---
            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.network(state)

class CompositionAgent:
    """The DQN agent, adapted to learn the optimal slate composition."""

    def __init__(self, state_size, action_size, device, learning_rate=1e-4, gamma=0.99):
        self.device = device
        self.state_size = state_size
        self.action_size = action_size # This will be 11 for our agent

        # --- Hyperparameters ---
        self.buffer_size = 1_000_000
        self.batch_size = 64
        self.gamma = gamma
        self.learning_rate = learning_rate
        
        # --- Epsilon-Greedy Exploration Parameters ---
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.99995 

        # --- MODIFIED: The Q-Network is now created with the correct action_size ---
        self.q_network = QNetwork(state_size, action_size).to(self.device)
        self.target_network = QNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # Sync the target network with the main network initially
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.memory = deque(maxlen=self.buffer_size)
        self.learn_step_counter = 0
        self.target_update_frequency = 1000 # Update target network every 1000 steps

    def choose_action(self, state, is_training=True):
        """Decides which action to take using an epsilon-greedy strategy."""
        if is_training and random.random() < self.epsilon:
            return random.choice(range(self.action_size))  # Explore
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return torch.argmax(q_values).item()  # Exploit

    def remember(self, state, action, reward, next_state, done):
        """Stores an experience tuple in the replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def learn(self):
        """Learns from a batch of experiences stored in memory."""
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Get Q-values for next states from the target network
        q_next = self.target_network(next_states).detach().max(1)[0].unsqueeze(1)
        
        # Calculate the target Q-value
        target_q_values = rewards + (self.gamma * q_next * (1 - dones))

        # Get the predicted Q-value from the main network
        predicted_q_values = self.q_network(states).gather(1, actions)

        # Calculate the loss and perform backpropagation
        loss = nn.MSELoss()(predicted_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon for exploration-exploitation trade-off
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # Periodically update the target network
        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())