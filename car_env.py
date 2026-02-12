import pygame
import random
import numpy as np


class Vehicle(pygame.sprite.Sprite):
    def __init__(self, image, x, y):
        super().__init__()
        image_scale = 45 / image.get_rect().width
        new_width = int(image.get_rect().width * image_scale)
        new_height = int(image.get_rect().height * image_scale)
        self.image = pygame.transform.scale(image, (new_width, new_height))
        self.rect = self.image.get_rect()
        self.rect.center = [x, y]


class PlayerVehicle(Vehicle):
    def __init__(self, x, y):
        image = pygame.image.load("images/car.png")
        super().__init__(image, x, y)


class CarGameEnv:
    """
    Discrete 3-lane car environment for RL.

    Actions:
      0 = LEFT
      1 = STAY
      2 = RIGHT

    Decision rules enforced:
      - Action-hold inside env (agent does NOT decide each frame)
      - Discrete lane changes (never skip lanes)
      - Cooldown after lane change (prevents rapid consecutive changes)

    State (6D):
      [lane_norm, dist_left, dist_center, dist_right, cooldown_norm, prev_action_norm]
    """

    def __init__(self, render=True, fps=60):
        pygame.init()

        self.width = 520
        self.height = 600
        self.screen_size = (self.width, self.height)
        self.render_enabled = render
        self.screen = pygame.display.set_mode(self.screen_size) if render else None
        pygame.display.set_caption("Self-Driving Lane Agent (DQN)")

        # colors
        self.gray = (100, 100, 100)
        self.red = (200, 0, 0)
        self.white = (255, 255, 255)
        self.yellow = (255, 232, 0)
        self.black = (0, 0, 0)

        # markers
        self.marker_width = 10
        self.marker_height = 50

        self.road = (100, 0, 300, self.height)
        self.left_edge_marker = (95, 0, self.marker_width, self.height)
        self.right_edge_marker = (395, 0, self.marker_width, self.height)

        # lanes
        self.left_lane = 150
        self.center_lane = 250
        self.right_lane = 350
        self.lanes = [self.left_lane, self.center_lane, self.right_lane]

        self.lane_marker_move_y = 0

        # traffic images
        image_filenames = ["pickup_truck.png", "semi_trailer.png", "taxi.png", "van.png"]
        self.vehicle_images = [pygame.image.load("images/" + f) for f in image_filenames]

        # crash image
        self.crash = pygame.image.load("images/crash.png")
        self.crash_rect = self.crash.get_rect()

        # fire image (optional)
        self.fire = None
        self.fire_rect = None
        try:
            fire_img = pygame.image.load("images/fire.png")
            self.fire = pygame.transform.scale(fire_img, (60, 60))
            self.fire_rect = self.fire.get_rect()
        except Exception:
            self.fire = None
            self.fire_rect = None

        self.clock = pygame.time.Clock()
        self.fps = fps

        # player start
        self.player_y = 400

        # decision timing + cooldown
        self.ACTION_HOLD_TICKS = 6
        self.COOLDOWN_DECISIONS = 1

        # reward shaping (stable)
        self.SAFE_THRESHOLD = 0.40
        self.STAY_BONUS_WHEN_SAFE = 0.06
        self.UNNECESSARY_CHANGE_PENALTY = 0.25
        self.DANGER_CHANGE_PENALTY = 0.05
        self.ZIGZAG_PENALTY = 0.25
        self.CRASH_PENALTY = 10.0
        self.SURVIVE_REWARD_PER_TICK = 0.02

        # HUD fields (set these from play/train if you want)
        self.hud_best_score = 0
        self.hud_episode = 1
        self.hud_mode = "DQN (Greedy)"
        self.hud_recording = False  # hide extra text if True

        self.reset()

    def set_hud(self, best_score=None, episode=None, mode=None, recording=None):
        if best_score is not None:
            self.hud_best_score = int(best_score)
        if episode is not None:
            self.hud_episode = int(episode)
        if mode is not None:
            self.hud_mode = str(mode)
        if recording is not None:
            self.hud_recording = bool(recording)

    def reset(self):
        self.gameover = False
        self.speed = 2
        self.score = 0

        # player always starts in middle lane
        self.player_group = pygame.sprite.Group()
        self.player = PlayerVehicle(self.center_lane, self.player_y)
        self.player_group.add(self.player)

        self.vehicle_group = pygame.sprite.Group()
        self.lane_marker_move_y = 0

        self.cooldown_left = 0
        self.prev_action = 1

        self.crash_rect.center = self.player.rect.center
        if self.fire_rect is not None:
            self.fire_rect.center = self.player.rect.center

        return self._get_state()

    def step(self, action):
        # allow window close
        if self.render_enabled:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit

        if self.gameover:
            s = self._get_state()
            return s, 0.0, True, {"score": self.score, "speed": self.speed, "lane_changed": 0}

        # enforce cooldown (decision level)
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            if action in (0, 2):
                action = 1

        # state before action for shaping
        state_before = self._get_state()
        player_lane_idx = int(round(state_before[0] * 2))
        lane_dists = state_before[1:4]
        current_lane_dist = float(lane_dists[player_lane_idx])

        # apply lane change ONCE per decision
        moved = False
        if action == 0 and self.player.rect.center[0] > self.left_lane:
            self.player.rect.x -= 100
            moved = True
        elif action == 2 and self.player.rect.center[0] < self.right_lane:
            self.player.rect.x += 100
            moved = True

        if moved:
            self.cooldown_left = self.COOLDOWN_DECISIONS

        # side-swipe collision immediately after lane change
        if moved:
            for vehicle in self.vehicle_group:
                if pygame.sprite.collide_rect(self.player, vehicle):
                    self.gameover = True
                    self.crash_rect.center = self.player.rect.center
                    if self.fire_rect is not None:
                        self.fire_rect.center = self.player.rect.center
                    break

        # advance world ACTION_HOLD_TICKS ticks
        passed_total = 0
        ticks_survived = 0

        for _ in range(self.ACTION_HOLD_TICKS):
            if self.gameover:
                break

            self._maybe_add_vehicle()

            passed_this_tick = 0
            for vehicle in list(self.vehicle_group):
                vehicle.rect.y += self.speed

                if vehicle.rect.top >= self.height:
                    vehicle.kill()
                    self.score += 1
                    passed_this_tick += 1

                    if self.score > 0 and self.score % 5 == 0:
                        self.speed += 1

            passed_total += passed_this_tick

            # head-on collision
            if pygame.sprite.spritecollide(self.player, self.vehicle_group, True):
                self.gameover = True
                self.crash_rect.center = self.player.rect.center
                if self.fire_rect is not None:
                    self.fire_rect.center = self.player.rect.center
                break

            ticks_survived += 1

            if self.render_enabled:
                self._render()

        next_state = self._get_state()
        done = self.gameover

        # reward
        reward = 0.0
        reward += self.SURVIVE_REWARD_PER_TICK * ticks_survived
        reward += 1.0 * passed_total

        if current_lane_dist > self.SAFE_THRESHOLD:
            if action == 1:
                reward += self.STAY_BONUS_WHEN_SAFE
            elif moved:
                reward -= self.UNNECESSARY_CHANGE_PENALTY
        else:
            if moved:
                reward -= self.DANGER_CHANGE_PENALTY

        if (self.prev_action == 0 and action == 2) or (self.prev_action == 2 and action == 0):
            reward -= self.ZIGZAG_PENALTY

        self.prev_action = action

        if done:
            reward -= self.CRASH_PENALTY

        return next_state, reward, done, {"score": self.score, "speed": self.speed, "lane_changed": int(moved)}

    def render_start_screen(self):
        """Draw a start screen and wait handled by play_dqn.py."""
        if not self.render_enabled:
            return

        self.clock.tick(self.fps)
        self.screen.fill(self.black)

        # draw road backdrop for style
        pygame.draw.rect(self.screen, self.gray, self.road)
        pygame.draw.rect(self.screen, self.yellow, self.left_edge_marker)
        pygame.draw.rect(self.screen, self.yellow, self.right_edge_marker)

        title_font = pygame.font.Font(pygame.font.get_default_font(), 26)
        font = pygame.font.Font(pygame.font.get_default_font(), 18)
        small = pygame.font.Font(pygame.font.get_default_font(), 16)

        t1 = title_font.render("SELF-DRIVING LANE AGENT", True, self.white)
        t2 = font.render("Mode: " + self.hud_mode, True, self.white)
        t3 = small.render("Press ENTER to Start", True, self.white)
        t4 = small.render("Press Q or ESC to Quit", True, self.white)
        t5 = small.render(f"Best Score: {self.hud_best_score}", True, self.white)

        self.screen.blit(t1, (self.width // 2 - t1.get_width() // 2, 140))
        self.screen.blit(t2, (self.width // 2 - t2.get_width() // 2, 190))
        self.screen.blit(t5, (self.width // 2 - t5.get_width() // 2, 220))
        self.screen.blit(t3, (self.width // 2 - t3.get_width() // 2, 270))
        self.screen.blit(t4, (self.width // 2 - t4.get_width() // 2, 295))

        pygame.display.update()

    def _maybe_add_vehicle(self):
        if len(self.vehicle_group) >= 2:
            return

        add_vehicle = True
        for vehicle in self.vehicle_group:
            if vehicle.rect.top < vehicle.rect.height * 1.5:
                add_vehicle = False

        if not add_vehicle:
            return

        lane = random.choice(self.lanes)
        image = random.choice(self.vehicle_images)
        vehicle = Vehicle(image, lane, self.height / -2)
        self.vehicle_group.add(vehicle)

    def _render(self):
        self.clock.tick(self.fps)

        self.screen.fill(self.black)

        pygame.draw.rect(self.screen, self.gray, self.road)
        pygame.draw.rect(self.screen, self.yellow, self.left_edge_marker)
        pygame.draw.rect(self.screen, self.yellow, self.right_edge_marker)

        self.lane_marker_move_y += self.speed * 2
        if self.lane_marker_move_y >= self.marker_height * 2:
            self.lane_marker_move_y = 0

        for y in range(self.marker_height * -2, self.height, self.marker_height * 2):
            pygame.draw.rect(
                self.screen,
                self.white,
                (self.left_lane + 45, y + self.lane_marker_move_y, self.marker_width, self.marker_height),
            )
            pygame.draw.rect(
                self.screen,
                self.white,
                (self.center_lane + 45, y + self.lane_marker_move_y, self.marker_width, self.marker_height),
            )

        # draw traffic always
        self.vehicle_group.draw(self.screen)

        # draw player only if not gameover
        if not self.gameover:
            self.player_group.draw(self.screen)

        # HUD
        font = pygame.font.Font(pygame.font.get_default_font(), 18)
        small = pygame.font.Font(pygame.font.get_default_font(), 16)

        self.screen.blit(font.render(f"Score: {self.score}", True, self.white), (15, 15))
        self.screen.blit(font.render(f"Speed: {self.speed}", True, self.white), (15, 38))

        if not self.hud_recording:
            self.screen.blit(small.render(f"Best: {self.hud_best_score}", True, self.white), (15, 62))
            self.screen.blit(small.render(f"Episode: {self.hud_episode}", True, self.white), (15, 82))
            self.screen.blit(small.render(self.hud_mode, True, self.white), (15, 102))

        if self.gameover:
            # crash + fire centered on car position
            self.crash_rect.center = self.player.rect.center
            self.screen.blit(self.crash, self.crash_rect)

            if self.fire is not None and self.fire_rect is not None:
                self.fire_rect.center = self.crash_rect.center
                self.screen.blit(self.fire, self.fire_rect)

            pygame.draw.rect(self.screen, self.red, (0, 150, self.width, 150))

            t1 = font.render("GAME OVER", True, self.white)
            t2 = small.render(f"Final Score: {self.score}   Speed: {self.speed}", True, self.white)
            t3 = small.render("Press R to Restart   |   Press Q to Quit", True, self.white)

            self.screen.blit(t1, (self.width // 2 - t1.get_width() // 2, 170))
            self.screen.blit(t2, (self.width // 2 - t2.get_width() // 2, 205))
            self.screen.blit(t3, (self.width // 2 - t3.get_width() // 2, 235))

        pygame.display.update()

    def _get_state(self):
        px = self.player.rect.center[0]
        if px <= self.left_lane:
            lane_idx = 0
        elif px >= self.right_lane:
            lane_idx = 2
        else:
            lane_idx = 1

        max_dist = float(self.height)
        py = float(self.player.rect.y)

        dists = [1.0, 1.0, 1.0]
        lane_to_idx = {self.left_lane: 0, self.center_lane: 1, self.right_lane: 2}

        for vehicle in self.vehicle_group:
            li = lane_to_idx.get(vehicle.rect.center[0], None)
            if li is None:
                continue
            dy = py - float(vehicle.rect.y)
            if dy > 0:
                norm = max(0.0, min(1.0, dy / max_dist))
                dists[li] = min(dists[li], norm)

        denom = float(self.COOLDOWN_DECISIONS) if self.COOLDOWN_DECISIONS > 0 else 1.0
        cooldown_norm = float(self.cooldown_left) / denom
        prev_action_norm = float(self.prev_action) / 2.0

        return np.array(
            [lane_idx / 2.0, dists[0], dists[1], dists[2], cooldown_norm, prev_action_norm],
            dtype=np.float32,
        )
