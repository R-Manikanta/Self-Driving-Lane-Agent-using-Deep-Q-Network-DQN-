from car_env import CarGameEnv
import random
import time

env = CarGameEnv(render=True, fps=100)
state = env.reset()

last_score = -1

while True:
    # Slightly less chaotic than pure random:
    # (still random, but won't spam lane changes every frame)
    if random.random() < 0.15:
        action = random.choice([0, 2])   # sometimes change lane
    else:
        action = 1                       # mostly stay

    next_state, reward, done, info = env.step(action)

    # Print whenever score changes so you can confirm speed increase
    if info["score"] != last_score:
        last_score = info["score"]
        print(f"Score={info['score']}  Speed={info['speed']}")

    if done:
        # Pause so you can SEE the crash + gameover overlay
        time.sleep(1.0)
        state = env.reset()
        last_score = -1
    else:
        state = next_state
