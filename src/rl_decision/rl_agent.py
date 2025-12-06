# rl_decision/rl_agent.py
import numpy as np
import pickle
import os
from collections import defaultdict

NUM_LANES = 3
NUM_ACTIONS = 3   # 0=straight, 1=left, 2=right
DISTANCE_BINS = 3  # 0=<40, 1=<120, 2>120

def discretize_dist(d):
    if d is None or (isinstance(d, float) and np.isinf(d)):
        return 2
    d = float(d)
    if d <= 40: return 0
    if d <= 120: return 1
    return 2

def state_to_index(lane, dist_bin):
    return int(lane) * DISTANCE_BINS + int(dist_bin)

class RLAgent:
    def __init__(self):
        self.q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float32))

    def get_action(self, state_idx, epsilon=0.1):
        if np.random.rand() < epsilon:
            return int(np.random.randint(0, NUM_ACTIONS))
        q_vals = self.q_table[int(state_idx)]
        return int(np.argmax(q_vals))

    def update_q_value(self, s, a, r, s2, lr, gamma):
        s = int(s); a = int(a); s2 = int(s2)
        q_next = np.max(self.q_table[s2])
        self.q_table[s][a] += lr * (r + gamma * q_next - self.q_table[s][a])

    def save_q_table(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {int(k): v.tolist() for k, v in self.q_table.items()}
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load_q_table(self, path):
        if not os.path.exists(path): return
        with open(path, "rb") as f:
            data = pickle.load(f)
        for k, v in data.items():
            self.q_table[int(k)] = np.array(v, dtype=np.float32)

    def extract_state(self, obstacles, agent_lane, agent_y):
        nearest = float("inf")
        for lane, oy in obstacles:
            if lane == agent_lane and oy < agent_y:
                nearest = min(nearest, agent_y - oy)
        dist_bin = discretize_dist(nearest)
        return state_to_index(agent_lane, dist_bin)


# ---------- SIMPLE CAR ENVIRONMENT (for training) ----------
class CarEnvironment:
    def __init__(self, height=400):
        self.height = height
        self.reset()

    def reset(self):
        self.lane = np.random.randint(0, NUM_LANES)
        self.y = self.height - 50
        self.obstacles = []
        self.steps = 0
        return self.get_state()

    def nearest(self):
        ahead = [oy for ln, oy in self.obstacles if ln == self.lane and oy < self.y]
        if not ahead: return float("inf")
        return self.y - max(ahead)

    def get_state(self):
        dist = self.nearest()
        return state_to_index(self.lane, discretize_dist(dist))

    def step(self, action):
        prev_lane = self.lane
        if action == 1 and self.lane > 0:
            self.lane -= 1
        elif action == 2 and self.lane < NUM_LANES - 1:
            self.lane += 1

        # Spawn obstacle
        if np.random.rand() < 0.2:
            self.obstacles.append((np.random.randint(0, NUM_LANES), 0))

        # Move obstacles
        self.obstacles = [(ln, oy + 5) for ln, oy in self.obstacles if oy < self.height+50]

        # Collision
        for ln, oy in self.obstacles:
            if ln == self.lane and abs(oy - self.y) < 30:
                return self.get_state(), -100, True

        reward = 1
        if self.nearest() <= 40: reward -= 10
        if self.lane != prev_lane: reward -= 2

        self.steps += 1
        done = self.steps >= 200
        return self.get_state(), reward, done


# --------------- TRAINING FUNCTION ----------------
def train_rl(episodes=3000, lr=0.2, gamma=0.95,
             eps_start=0.7, eps_end=0.05, eps_decay=0.999,
             save_path="data/q_table.pkl"):
    
    agent = RLAgent()
    env = CarEnvironment()
    eps = eps_start

    for ep in range(episodes):
        s = env.reset()
        total_r = 0

        while True:
            a = agent.get_action(s, epsilon=eps)
            s2, r, done = env.step(a)
            agent.update_q_value(s, a, r, s2, lr, gamma)
            s = s2
            total_r += r
            if done: break
        
        eps = max(eps_end, eps * eps_decay)
        if (ep+1) % 500 == 0:
            print(f"EP {ep+1} reward={total_r:.1f} eps={eps:.3f}")

    agent.save_q_table(save_path)
    print("Training complete:", save_path)
    return agent


if __name__ == "__main__":
    train_rl(episodes=30000)
