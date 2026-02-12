from car_env import CarGameEnv
from dqn_agent import DQNAgent
import pygame

def wait_for_start(env):
    """Start screen loop."""
    while True:
        env.render_start_screen()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    return True
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return False

def wait_gameover_choice(env):
    """Game over screen loop: R restart, Q quit."""
    while True:
        env._render()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return "restart"
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return "quit"

def main():
    env = CarGameEnv(render=True, fps=60)

    agent = DQNAgent(state_dim=6, action_dim=3)
    agent.load("models/dqn_best.pt")

    best_score = 0
    episode = 1
    mode = "DQN (Greedy) | V: Recording Mode"

    recording_mode = False
    env.set_hud(best_score=best_score, episode=episode, mode=mode, recording=recording_mode)

    # Start screen
    if not wait_for_start(env):
        print("Exited.")
        return

    state = env.reset()

    running = True
    while running:
        # allow toggle recording mode anytime
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_v:
                recording_mode = not recording_mode
                env.set_hud(recording=recording_mode)

        # Greedy action for demo
        action = agent.act(state, greedy=True)
        next_state, reward, done, info = env.step(action)
        state = next_state

        best_score = max(best_score, info.get("score", 0))
        env.set_hud(best_score=best_score, episode=episode)

        if done:
            choice = wait_gameover_choice(env)
            if choice == "restart":
                episode += 1
                env.set_hud(episode=episode)
                state = env.reset()
            else:
                running = False

    print("Exited.")

if __name__ == "__main__":
    main()
