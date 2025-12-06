# demo_rl_pygame.py
import pygame
import sys
import numpy as np
from rl_decision.rl_agent import RLAgent

pygame.init()

WIN_W, WIN_H = 500, 600
LANES = 3
LANE_W = WIN_W // LANES
CAR_W, CAR_H = 40, 60
FPS = 30

screen = pygame.display.set_mode((WIN_W, WIN_H))
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 20)

BLUE = (80,150,255)
RED  = (230,60,60)
WHITE= (255,255,255)
GREY = (40,40,40)

def draw_car(x, y, color):
    pygame.draw.rect(screen, color, (x - CAR_W//2, y - CAR_H//2, CAR_W, CAR_H))

def main():
    agent = RLAgent()
    agent.load_q_table("data/q_table.pkl")

    agent_lane = 1
    agent_y = WIN_H - 80

    obstacles = []
    spawn_timer = 0
    collision_count = 0

    print("Starting simple RL demo...")

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False

        # spawn
        spawn_timer += 1
        if spawn_timer > FPS * 1.2:
            lane = np.random.randint(0, 3)
            obstacles.append([lane, 0])
            spawn_timer = 0

        # move obstacles
        for ob in obstacles:
            ob[1] += 5
        obstacles = [ob for ob in obstacles if ob[1] < WIN_H + 40]

        # extract state
        nearest = float("inf")
        for ln, oy in obstacles:
            if ln == agent_lane and oy < agent_y:
                nearest = min(nearest, agent_y - oy)

        dist_bin = 2 if nearest > 120 else (1 if nearest > 40 else 0)
        state_idx = agent_lane * 3 + dist_bin

        # RL action
        a = agent.get_action(state_idx, epsilon=0.0)
        if a == 1 and agent_lane > 0: agent_lane -= 1
        elif a == 2 and agent_lane < 2: agent_lane += 1

        # collision
        for ln, oy in obstacles:
            if ln == agent_lane and abs(oy - agent_y) < 30:
                collision_count += 1
                agent_lane = 1
                obstacles = []
                break

        # draw scene
        screen.fill(GREY)

        # lane lines
        for i in range(1, LANES):
            pygame.draw.line(screen, WHITE, (i * LANE_W, 0), (i * LANE_W, WIN_H), 3)

        # draw obstacles
        for ln, oy in obstacles:
            x = ln * LANE_W + LANE_W//2
            draw_car(x, oy, RED)

        # draw agent
        ax = agent_lane * LANE_W + LANE_W//2
        draw_car(ax, agent_y, BLUE)

        text = font.render(f"Action: {['Straight','Left','Right'][a]}", True, WHITE)
        screen.blit(text, (10, 10))
        screen.blit(font.render(f"Collisions: {collision_count}", True, WHITE), (10, 35))

        pygame.display.update()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
