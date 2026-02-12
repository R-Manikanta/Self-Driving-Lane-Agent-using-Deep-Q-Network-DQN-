# 🚗 Self-Driving Lane Agent using Deep Q-Network (DQN)

## 📌 Overview

This project implements an autonomous lane navigation agent using **Deep Reinforcement Learning**.  
The agent learns optimal lane-switching behavior to avoid collisions in a simulated traffic environment built using **Pygame**.

The system uses a **Deep Q-Network (DQN)** trained with experience replay and epsilon-greedy exploration to learn optimal driving behavior through interaction with the environment.

---

## 🧠 Technical Stack

- Python
- PyTorch
- Pygame
- NumPy
- Deep Reinforcement Learning (DQN)

---

## 🎯 Problem Statement

Design and train an intelligent agent capable of:

- Navigating a 3-lane road
- Avoiding incoming traffic
- Learning safe lane-switching strategies
- Maximizing survival time and score

The agent learns entirely from reward feedback through environment interaction.

---

## 🧩 Environment Design

### 🔹 Action Space (Discrete)

| Action | Description |
|--------|------------|
| 0 | Move Left |
| 1 | Stay |
| 2 | Move Right |

---

### 🔹 State Representation (6-Dimensional Vector)
[lane_norm,
distance_left,
distance_center,
distance_right,
cooldown_norm,
prev_action_norm
]


#### State Explanation

- `lane_norm` → Current lane (normalized)
- `distance_left` → Distance to nearest vehicle in left lane
- `distance_center` → Distance to nearest vehicle in center lane
- `distance_right` → Distance to nearest vehicle in right lane
- `cooldown_norm` → Lane-change cooldown indicator
- `prev_action_norm` → Previous action taken (normalized)

---

## 🏆 Key Features

- Deep Q-Network (DQN)
- Experience Replay Buffer
- Epsilon-Greedy Exploration Strategy
- Reward Shaping for Stable Learning
- Action-Hold Mechanism
- Lane-Change Cooldown Constraint
- Gradually Increasing Traffic Speed
- Model Saving and Loading
- Training Performance Logging

---

## 📈 Training Process

1. Initialize replay buffer and neural network  
2. Interact with the environment  
3. Store transitions `(state, action, reward, next_state)`  
4. Sample mini-batches from replay memory  
5. Compute target Q-values using Temporal Difference learning  
6. Update network weights using backpropagation  
7. Gradually decay exploration rate (epsilon)  

---

## 📊 Reward Design

The reward function encourages:

- Surviving longer
- Passing vehicles successfully
- Making safe lane changes
- Avoiding unnecessary zig-zag movements
- Strongly penalizing collisions

---

## 🚀 How to Run

### 1️⃣ Install Dependencies

pip install -r requirements.txt ```
2️⃣ Train the Model
python train_dqn.py


This will:

Train the DQN agent

Save the best model to models/dqn_best.pt

Generate training logs

3️⃣ Run the Trained Agent
python play_dqn.py


The trained DQN agent will control the vehicle autonomously.

🧠 Algorithm Details

This project implements:

Model-Free Reinforcement Learning

Value-Based Learning

Deep Q-Network (DQN)

Off-Policy Learning

Neural Function Approximation

📌 Results

The agent learns stable lane-switching behavior.

Collision frequency decreases during training.

Lane-change stability improves over time.

Performance increases as epsilon decays.

🔮 Future Improvements

AI vs Human comparison mode

Explainable AI decision module

Vision-based CNN state input

Language-conditioned driving behavior

Multi-agent traffic simulation

👨‍💻 Author

Manikanta Rajulapati
Master’s in Computer Science
Focus: AI / Machine Learning / Deep Learning
