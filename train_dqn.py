from car_env import CarGameEnv
from dqn_agent import DQNAgent
import os
import csv

def train(episodes=600, max_decisions=2000):
    os.makedirs("models", exist_ok=True)

    env = CarGameEnv(render=False, fps=60)
    agent = DQNAgent(state_dim=6, action_dim=3)

    best_score = 0
    log_path = "training_log.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "score", "best_score", "epsilon", "avg_loss", "lane_changes"])

        for ep in range(1, episodes + 1):
            state = env.reset()
            done = False
            losses = []
            decisions = 0
            lane_changes = 0

            while not done and decisions < max_decisions:
                action = agent.act(state, greedy=False)
                next_state, reward, done, info = env.step(action)

                lane_changes += int(info.get("lane_changed", 0))

                agent.remember(state, action, reward, next_state, done)
                loss = agent.train_step(batch_size=64)
                if loss is not None:
                    losses.append(loss)

                state = next_state
                decisions += 1

            score = int(info.get("score", 0))
            if score > best_score:
                best_score = score
                agent.save("models/dqn_best.pt")

            avg_loss = (sum(losses) / len(losses)) if losses else 0.0
            writer.writerow([ep, score, best_score, round(agent.epsilon, 4), round(avg_loss, 6), lane_changes])

            if ep % 10 == 0:
                print(
                    f"Ep {ep:3d} | Score={score:3d} | Best={best_score:3d} | "
                    f"Eps={agent.epsilon:.2f} | AvgLoss={avg_loss:.4f} | LaneChanges={lane_changes}"
                )

    print(f"\n✅ Training finished.")
    print(f"✅ Best model saved: models/dqn_best.pt")
    print(f"✅ Log saved: {log_path}")

    # Auto-plot (optional but recruiter-friendly)
    try:
        import matplotlib.pyplot as plt

        episodes_list, scores, bests = [], [], []
        with open(log_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                episodes_list.append(int(row["episode"]))
                scores.append(int(row["score"]))
                bests.append(int(row["best_score"]))

        plt.figure()
        plt.plot(episodes_list, scores, label="Score")
        plt.plot(episodes_list, bests, label="Best Score")
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.title("DQN Training Progress")
        plt.legend()
        plt.tight_layout()
        plt.savefig("training_plot.png")
        plt.close()

        print("✅ Plot saved: training_plot.png")

    except Exception as e:
        print("Plot skipped (matplotlib not available or error):", e)

if __name__ == "__main__":
    train(episodes=600)
