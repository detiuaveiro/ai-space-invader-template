"""Hard progression and continuous formation motion using the reference game rules."""

from server.logic import BASE_DIVE_SPEED, SpaceInvaders


class HardSpaceInvaders(SpaceInvaders):
    """Increase pressure after wave 5 while preserving the original game mechanics."""

    def reset_game(self):
        super().reset_game()
        self.formation_phase = 0.0

    def dive_speed(self):
        extra_waves = max(0, self.wave - 5)
        return min(18.0, super().dive_speed() + 0.25 * extra_waves)

    def dive_cooldown_now(self):
        extra_waves = max(0, self.wave - 5)
        return max(0.3, super().dive_cooldown_now() - 0.05 * extra_waves)

    def max_divers(self):
        extra_waves = max(0, self.wave - 5)
        return min(5, super().max_divers() + extra_waves // 5)

    def update(self, dt):
        if self.game_over:
            return

        # The reference update computes formation angles as speed * elapsed time.
        # Feed it an equivalent time derived from the accumulated phase so a speed
        # change affects only future motion, not the phase already travelled.
        scale = self.dive_speed() / BASE_DIVE_SPEED
        self.formation_phase += scale * dt
        real_elapsed = self.time_elapsed
        self.time_elapsed = self.formation_phase / scale - dt
        try:
            super().update(dt)
        finally:
            self.time_elapsed = real_elapsed + dt
