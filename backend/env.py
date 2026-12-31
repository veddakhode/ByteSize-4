from typing import Any

from backend.config import load_video_settings


class WorldForgeEnv:
    """Simple 2D environment for WorldForge player movement."""

    ACTIONS = {"W", "A", "S", "D", "RESET"}

    def __init__(
        self,
        step_size: int = 24,
        max_steps: int = 1000,
        square_size: int = 60,
    ) -> None:
        if step_size <= 0:
            raise ValueError("step_size must be greater than zero")

        if max_steps <= 0:
            raise ValueError("max_steps must be greater than zero")

        if square_size <= 0:
            raise ValueError("square_size must be greater than zero")

        settings = load_video_settings()

        self.width = settings.width
        self.height = settings.height
        self.step_size = step_size
        self.max_steps = max_steps
        self.square_size = square_size

        self.max_x = max(0, self.width - self.square_size)
        self.max_y = max(0, self.height - self.square_size)

        self.x = 0
        self.y = 0
        self.step_count = 0

        self.reset()

    def _get_observation(self) -> dict[str, Any]:
        """Return the current environment state."""

        return {
            "position": {
                "x": self.x,
                "y": self.y,
            },
            "bounds": {
                "max_x": self.max_x,
                "max_y": self.max_y,
            },
            "step_count": self.step_count,
        }

    def reset(self) -> dict[str, Any]:
        """Reset the player to the centre of the environment."""

        self.x = max(0, (self.width - self.square_size) // 2)
        self.y = max(0, (self.height - self.square_size) // 2)
        self.step_count = 0

        return self._get_observation()

    def step(
        self,
        action: str,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply an action and return observation and episode information."""

        if not isinstance(action, str):
            raise TypeError("action must be a string")

        key = action.strip().upper()

        if key not in self.ACTIONS:
            raise ValueError(
                "Invalid action. Use W, A, S, D or RESET."
            )

        old_x = self.x
        old_y = self.y

        if key == "RESET":
            self.reset()

        else:
            if key == "W":
                self.y -= self.step_size

            elif key == "S":
                self.y += self.step_size

            elif key == "A":
                self.x -= self.step_size

            elif key == "D":
                self.x += self.step_size

            self.x = min(max(0, self.x), self.max_x)
            self.y = min(max(0, self.y), self.max_y)

        self.step_count += 1

        reward = 0.0
        terminated = False
        truncated = self.step_count >= self.max_steps

        observation = self._get_observation()

        info = {
            "action": key,
            "moved": (self.x, self.y) != (old_x, old_y),
            "step_count": self.step_count,
        }

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )