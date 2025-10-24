"""
Hybrid agent that combines backward tracing supervised learning
with reinforcement learning for optimal trading.

Strategy:
1. Use backward tracing to identify hindsight-optimal trades
2. Train neural network on these optimal actions (supervised learning)
3. Fine-tune with reinforcement learning in the environment
4. Combine insights from statistical analysis with learned policies
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Dict, List, Tuple, Optional
import pickle
from collections import deque
import random

from ..analysis.backward_tracer import BackwardTracer


class HybridTradingAgent:
    """
    Agent that learns from hindsight-optimal trades and refines with RL.
    """

    def __init__(
        self,
        state_shape: Tuple,
        n_actions: int = 13,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        """
        Initialize hybrid agent.

        Args:
            state_shape: Shape of observation space
            n_actions: Number of possible actions
            learning_rate: Learning rate for neural network
            gamma: Discount factor for RL
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon value
        """
        self.state_shape = state_shape
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Build neural network
        self.model = self._build_network()
        self.target_model = self._build_network()
        self.update_target_model()

        # Experience replay buffer
        self.memory = deque(maxlen=10000)
        self.batch_size = 64

        # Training statistics
        self.training_history = {
            'supervised_loss': [],
            'rl_loss': [],
            'epsilon': [],
            'rewards': []
        }

    def _build_network(self) -> keras.Model:
        """
        Build neural network for action prediction.

        Architecture:
        - LSTM layers to capture temporal patterns
        - Dense layers for decision making
        - Output layer with n_actions neurons
        """
        inputs = keras.Input(shape=self.state_shape)

        # Flatten if needed for LSTM
        if len(self.state_shape) == 2:
            x = inputs
        else:
            x = layers.Flatten()(inputs)
            x = layers.Reshape((self.state_shape[0], -1))(x)

        # LSTM layers to capture temporal dependencies
        x = layers.LSTM(128, return_sequences=True)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.2)(x)

        # Dense layers
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation='relu')(x)

        # Output layer (Q-values for each action)
        outputs = layers.Dense(self.n_actions, activation='linear')(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )

        return model

    def update_target_model(self):
        """Copy weights from main model to target model."""
        self.target_model.set_weights(self.model.get_weights())

    def pretrain_from_optimal_trades(
        self,
        backward_tracer: BackwardTracer,
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict:
        """
        Pretrain network using supervised learning from backward-traced optimal trades.

        Args:
            backward_tracer: BackwardTracer instance with optimal trades identified
            epochs: Number of training epochs
            batch_size: Batch size for training

        Returns:
            Training history
        """
        print("\n" + "="*60)
        print("PHASE 1: SUPERVISED PRETRAINING FROM OPTIMAL TRADES")
        print("="*60)

        # Get optimal trades
        if not backward_tracer.all_optimal_trades:
            backward_tracer.find_all_optimal_trades()

        # Create training data
        X_train, y_actions, y_sizes = backward_tracer.create_training_dataset(lookback=10)

        # Reshape X to match our state shape if needed
        # We need to reshape from (n_samples, lookback*features) to (n_samples, window_size, n_features)
        n_samples = len(X_train)
        lookback = 11  # 10 lookback + current
        n_features = X_train.shape[1] // lookback

        X_reshaped = X_train.reshape(n_samples, lookback, n_features)

        # Pad or truncate to match expected state shape
        if lookback < self.state_shape[0]:
            # Pad with zeros
            padding = np.zeros((n_samples, self.state_shape[0] - lookback, n_features))
            X_reshaped = np.concatenate([padding, X_reshaped], axis=1)
        elif lookback > self.state_shape[0]:
            # Take most recent steps
            X_reshaped = X_reshaped[:, -self.state_shape[0]:, :]

        # Create one-hot encoded targets for actions
        y_one_hot = np.zeros((len(y_actions), self.n_actions))
        for i, action in enumerate(y_actions):
            # Map backward tracer actions to environment actions
            # 0=hold->0, 1=buy->1-3, 2=sell->4-6, 3=short->7-9, 4=cover->10-12
            if action == 0:
                env_action = 0  # Hold
            elif action == 1:  # Buy
                size_mult = y_sizes[i] if i < len(y_sizes) else 0
                env_action = min(1 + size_mult, 3)  # Actions 1-3
            elif action == 2:  # Sell
                env_action = 6  # Full sell (100%)
            elif action == 3:  # Short
                size_mult = y_sizes[i] if i < len(y_sizes) else 0
                env_action = min(7 + size_mult, 9)  # Actions 7-9
            elif action == 4:  # Cover
                env_action = 12  # Full cover (100%)
            else:
                env_action = 0

            y_one_hot[i, env_action] = 1.0

        # For supervised learning, we want the network to output high Q-values
        # for the optimal actions. We'll set target Q-values as:
        # - High value (100) for optimal action
        # - Low value (0) for other actions
        y_targets = np.where(y_one_hot == 1, 100.0, 0.0)

        # Train the model
        print(f"\nTraining on {len(X_reshaped)} samples...")
        history = self.model.fit(
            X_reshaped,
            y_targets,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )

        # Update target model
        self.update_target_model()

        # Store training history
        self.training_history['supervised_loss'] = history.history['loss']

        print(f"\nPretraining complete!")
        print(f"Final loss: {history.history['loss'][-1]:.4f}")
        print(f"Validation loss: {history.history['val_loss'][-1]:.4f}")

        return history.history

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy.

        Args:
            state: Current state
            training: Whether in training mode (exploration)

        Returns:
            Selected action
        """
        # Epsilon-greedy exploration
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.n_actions)

        # Predict Q-values
        state = state.reshape(1, *self.state_shape)
        q_values = self.model.predict(state, verbose=0)[0]

        # Choose action with highest Q-value
        return np.argmax(q_values)

    def replay(self) -> Optional[float]:
        """
        Train on batch of experiences from replay buffer.

        Returns:
            Training loss if batch was processed, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None

        # Sample random batch
        batch = random.sample(self.memory, self.batch_size)

        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        dones = np.array([exp[4] for exp in batch])

        # Predict Q-values for current states
        current_q_values = self.model.predict(states, verbose=0)

        # Predict Q-values for next states using target network
        next_q_values = self.target_model.predict(next_states, verbose=0)

        # Update Q-values using Bellman equation
        targets = current_q_values.copy()
        for i in range(self.batch_size):
            if dones[i]:
                targets[i, actions[i]] = rewards[i]
            else:
                targets[i, actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])

        # Train model
        history = self.model.fit(states, targets, epochs=1, verbose=0)
        loss = history.history['loss'][0]

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss

    def train_episode(
        self,
        env,
        render: bool = False
    ) -> Dict:
        """
        Train for one episode.

        Args:
            env: Trading environment
            render: Whether to render episode

        Returns:
            Episode statistics
        """
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        losses = []

        done = False
        truncated = False

        while not (done or truncated):
            # Choose action
            action = self.act(state, training=True)

            # Take action
            next_state, reward, done, truncated, info = env.step(action)

            # Store experience
            self.remember(state, action, reward, next_state, done or truncated)

            # Train on replay buffer
            loss = self.replay()
            if loss is not None:
                losses.append(loss)

            total_reward += reward
            steps += 1
            state = next_state

            if render:
                env.render()

        # Get final performance
        performance = env.get_episode_performance()

        return {
            'total_reward': total_reward,
            'steps': steps,
            'avg_loss': np.mean(losses) if losses else 0,
            'epsilon': self.epsilon,
            **performance
        }

    def train(
        self,
        env,
        episodes: int = 100,
        update_target_every: int = 10,
        verbose: bool = True
    ) -> List[Dict]:
        """
        Train agent for multiple episodes.

        Args:
            env: Trading environment
            episodes: Number of episodes
            update_target_every: Update target network every N episodes
            verbose: Print progress

        Returns:
            List of episode statistics
        """
        print("\n" + "="*60)
        print("PHASE 2: REINFORCEMENT LEARNING FINE-TUNING")
        print("="*60)

        episode_stats = []

        for episode in range(episodes):
            stats = self.train_episode(env)
            episode_stats.append(stats)

            # Update target network
            if episode % update_target_every == 0:
                self.update_target_model()

            if verbose and episode % 10 == 0:
                print(f"\nEpisode {episode}/{episodes}")
                print(f"  Reward: {stats['total_reward']:.2f}")
                print(f"  Return: {stats['total_return_pct']:.2f}%")
                print(f"  Sharpe: {stats['sharpe_ratio']:.2f}")
                print(f"  Trades: {stats['total_trades']}")
                print(f"  Win Rate: {stats['win_rate']:.2f}%")
                print(f"  Epsilon: {stats['epsilon']:.3f}")
                print(f"  Avg Loss: {stats['avg_loss']:.4f}")

        return episode_stats

    def save(self, filepath: str):
        """Save agent to file."""
        # Save model weights
        self.model.save(filepath + '_model.h5')
        self.target_model.save(filepath + '_target_model.h5')

        # Save hyperparameters and history
        metadata = {
            'state_shape': self.state_shape,
            'n_actions': self.n_actions,
            'epsilon': self.epsilon,
            'training_history': self.training_history
        }

        with open(filepath + '_metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)

        print(f"Agent saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'HybridTradingAgent':
        """Load agent from file."""
        # Load metadata
        with open(filepath + '_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)

        # Create agent
        agent = cls(
            state_shape=metadata['state_shape'],
            n_actions=metadata['n_actions']
        )

        # Load models
        agent.model = keras.models.load_model(filepath + '_model.h5')
        agent.target_model = keras.models.load_model(filepath + '_target_model.h5')

        # Restore state
        agent.epsilon = metadata['epsilon']
        agent.training_history = metadata['training_history']

        print(f"Agent loaded from {filepath}")
        return agent
