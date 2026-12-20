# Deep Q-Network (DQN) — CartPole

Debugging and tuning a **Deep Q-Network** until it solves **CartPole-v1** perfectly — the trained agent balances the pole for the full 500 steps every time.

<p align="center">
  <img src="GIFdqn.gif" width="480" alt="Trained DQN agent balancing the pole"/>
  <br><em>The trained DQN agent balancing the pole.</em>
</p>

---

## 🏁 Results

| Metric | Value |
|---|---|
| Final evaluation return | **500 / 500** — the maximum possible in CartPole-v1 ✅ |
| Training budget | 1 M environment steps |

![training curve](assets/training_curve.png)

*Average evaluation return during training. The agent first plateaus around 200–350, temporarily regresses (a classic DQN instability), then converges to the maximum return of 500.*

---

## 🛠️ What I did

The starting point was a DQN implementation that contained deliberate bugs. My work was to **find and fix them** and **tune the agent** until it reached the optimal policy:

| Bug | Fix |
|---|---|
| ε-schedule decayed towards the wrong bound | Linear decay now ends at `end_e` |
| TD target bootstrapped from the online Q-network | Use the **target network** for the bootstrapped value (stabilises learning) |
| ε-greedy acted on target-network values and picked the *worst* action (`argmin`) | Act on the online Q-network with `argmax` |
| Double-DQN target used the plain max | Select the next action with the online network, **evaluate it with the target network** |
| Loss was not squared | Mean-**squared** TD error |
| Wrong observation carried over at episode ends | Use the real next observation from the environment |

Then the hyperparameters were tuned for stable convergence:

| Parameter | Value |
|---|---|
| Learning rate | 3e-4 (Adam) |
| γ | 0.99 |
| Replay buffer | 1 M transitions |
| Batch size | 512 |
| Target-network sync | every 500 steps |
| ε schedule | 1.0 → 0.05 over the first 30 % of training |
| Train frequency | every 10 steps |

**Network:** MLP 4 → 16 → 64 → 2 (one Q-value per action), with a separate target network of the same shape.

---

## 📂 Repository structure

```
├── dqn.ipynb              # DQN / Double-DQN implementation, training and evaluation
├── utils/helper_fns.py    # Environment, evaluation, video and plotting helpers
├── logs/…/dqn.pt          # Trained agent
├── GIFdqn.gif             # Demo of the trained agent
└── assets/                # README images
```

## ⚙️ How to run

```bash
git clone https://github.com/chokegod/deep-q-learning-cartpole.git
cd deep-q-learning-cartpole
pip install torch gym numpy pandas matplotlib seaborn easydict ruamel.yaml tensorboard wandb
jupyter notebook dqn.ipynb
```

## 🎯 Skills shown
Debugging RL code · DQN internals (replay buffer, target network, ε-greedy, Double DQN) · hyperparameter tuning · experiment tracking with TensorBoard and Weights & Biases

## 📚 Context & references
Completed as a bonus-point assignment for the course *Reinforcement Learning and Learning-based Control* (DSME, RWTH Aachen University); the notebook framework was provided by the course.

- V. Mnih et al. — [*Playing Atari with Deep Reinforcement Learning*](https://arxiv.org/abs/1312.5602), 2013
- H. van Hasselt et al. — [*Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461), 2016
