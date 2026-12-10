"""Interactive player and live genome viewer, using the exact training physics."""
import argparse
import json
from pathlib import Path
from .game import Game, Rules
from .neat import Genome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genome', type=Path, help='JSON genome; omit to play yourself')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--fps', type=int, default=50, help='Playback speed; physics stays unchanged')
    parser.add_argument('--screenshot', type=Path, help='Save the first displayed frame to PNG')
    parser.add_argument('--smoke', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1 or args.fps < 1:
        parser.error('steps and fps must be positive')
    policy = Genome.deserialize(json.loads(args.genome.read_text())).policy() if args.genome else None
    import pygame
    pygame.init()
    try:
        screen = pygame.display.set_mode((960, 720))
        pygame.display.set_caption('Flappy Bird • NEAT Lab')
        font = pygame.font.Font(None, 27)
        title = pygame.font.Font(None, 45)
        clock = pygame.time.Clock()
        seed = args.seed
        game = Game(seed, Rules(steps=args.steps))
        started, paused, running = False, False, True
        ticks = 0
        def label(text, pos, color='#d7e8f4', big=False):
            screen.blit((title if big else font).render(text, True, color), pos)
        while running:
            flap = False
            single_step = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    if event.key in (pygame.K_SPACE, pygame.K_UP):
                        flap, started = True, True
                    if event.key == pygame.K_p:
                        paused = not paused
                    if event.key == pygame.K_PERIOD:
                        paused, single_step, started = True, True, True
                    if event.key in (pygame.K_r, pygame.K_n):
                        seed += event.key == pygame.K_n
                        game, started = Game(seed, Rules(steps=args.steps)), False
                    if event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                        args.fps = min(240, args.fps + 10)
                    if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        args.fps = max(10, args.fps - 10)
            if started and (not paused or single_step) and not game.done:
                game.step(policy(game.observation()) if policy else flap)
            screen.fill('#0c1729')
            label('FLAPPY / NEAT LAB', (30, 20), big=True)
            mode = args.genome.stem if policy else 'YOU / keyboard'
            label(f'{mode}  |  seed {seed}  |  {args.fps} fps', (30, 69))
            arena = pygame.Rect(30, 115, 900, 500)
            pygame.draw.rect(screen, '#e8f3fa', arena, border_radius=10)
            r = game.rules
            for x, center, _ in game.pipes:
                if -.2 < x < 1.1:
                    px, width = round(30 + x * 900), round(r.width * 900)
                    top, bottom = round((center-r.gap/2)*500), round((center+r.gap/2)*500)
                    pygame.draw.rect(screen, '#238268', (px, 115, width, top))
                    pygame.draw.rect(screen, '#238268', (px, 115+bottom, width, 500-bottom))
            # Hide pipe overflow beneath the UI; the arena is the collision boundary.
            pygame.draw.rect(screen, '#0c1729', (0, 0, 30, 720))
            pygame.draw.rect(screen, '#0c1729', (930, 0, 30, 720))
            pygame.draw.ellipse(screen, '#ffbb45', (30+(.2-r.radius)*900, 115+(game.y-r.radius)*500, r.radius*1800, r.radius*1000))
            label(f'SCORE {game.score:02d}     STEP {game.steps}/{r.steps}', (45, 130), '#152940')
            status = ('CRASH: ' + game.reason if game.dead else 'TIME LIMIT') if game.done else ('PAUSED' if paused else ('SPACE to start' if not started else ''))
            if status:
                label(status, (340, 335), '#152940', big=True)
            label('SPACE / UP: flap or start    P: pause    .: one step', (30, 635))
            label('R: same route    N: next seed    +/-: speed    ESC: exit', (30, 673))
            if args.screenshot is not None:
                pygame.image.save(screen, args.screenshot)
                args.screenshot = None
            pygame.display.flip()
            clock.tick(args.fps)
            ticks += 1
            if args.smoke and ticks >= 3:
                running = False
    finally:
        pygame.quit()

if __name__ == '__main__':
    main()
