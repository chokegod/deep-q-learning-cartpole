# Deep Q-Network (DQN) – CartPole

This project demonstrates my work on **improving and debugging a Deep Q-Network (DQN)** implementation to solve the **CartPole-v1** environment.  
I did not build the code entirely from scratch — instead, I focused on **identifying mistakes, correcting them, and ensuring the agent achieved optimal performance**.

---

## 🧠 What I Did
- Fixed issues in the DQN training loop and replay buffer
- Corrected target network updates to stabilize learning
- Tuned hyperparameters for better exploration and convergence
- Verified performance using TensorBoard logging
- Achieved **optimal policy (>200 average reward)** on CartPole

---

## 🚀 Results
- The agent successfully balances the pole for the maximum time steps allowed
- Training curve shows smooth improvement over episodes

<p align="center">
  <img src="./GIFdqn.gif" width="500"/>
  <br>
  <em>dqn agent balancing the CartPole</em>
</p>
---

## 🛠️ Tech Stack
- Python, PyTorch
- OpenAI Gym (CartPole-v1)
- TensorBoard / Weights & Biases for logging

---

## 🎯 Skills Shown
- Debugging reinforcement learning code
- Understanding DQN architecture (replay buffer, target network, epsilon-greedy)
- Hyperparameter tuning for stable RL training
- Experiment tracking and evaluation
