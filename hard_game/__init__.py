"""Optional harder rules for the shared Space Invaders game."""

from .logic import HardSpaceInvaders


def game_class(difficulty):
    """Return the game class for a named difficulty."""
    if difficulty == 'hard':
        return HardSpaceInvaders
    if difficulty == 'standard':
        from server.logic import SpaceInvaders

        return SpaceInvaders
    raise ValueError(f'Unknown difficulty: {difficulty}')
