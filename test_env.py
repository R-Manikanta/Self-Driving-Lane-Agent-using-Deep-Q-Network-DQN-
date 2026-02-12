from car_env import CarGameEnv
import time

env = CarGameEnv(render=True, fps=100)
state = env.reset()

DANGER_THRESHOLD = 0.25  # tune: smaller = waits longer, bigger = changes earlier

while True:
    player_lane = int(round(state[0] * 2))  # 0,1,2
    d_left, d_center, d_right = state[1], state[2], state[3]
    dists = [d_left, d_center, d_right]

    # Default action: stay
    action = 1

    # If danger in current lane, move to safest lane (max distance)
    if dists[player_lane] < DANGER_THRESHOLD:
        safest_lane = int(max(range(3), key=lambda i: dists[i]))
        if safest_lane < player_lane:
            action = 0  # LEFT
        elif safest_lane > player_lane:
            action = 2  # RIGHT
        else:
            action = 1  # stay (no better option)

    next_state, reward, done, info = env.step(action)
    state = next_state

    if done:
        time.sleep(1.0)
        state = env.reset()
