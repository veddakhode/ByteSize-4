import pytest

from backend.env import WorldForgeEnv


def test_environment_reset():
    env = WorldForgeEnv()

    observation = env.reset()

    assert observation["position"]["x"] == 610
    assert observation["position"]["y"] == 330
    assert observation["step_count"] == 0


def test_move_right():
    env = WorldForgeEnv()

    initial = env.reset()
    observation, reward, terminated, truncated, info = env.step("D")

    assert observation["position"]["x"] == initial["position"]["x"] + 24
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info["action"] == "D"
    assert info["moved"] is True


def test_move_left():
    env = WorldForgeEnv()

    env.reset()
    observation, _, _, _, _ = env.step("A")

    assert observation["position"]["x"] == 586


def test_invalid_action():
    env = WorldForgeEnv()

    with pytest.raises(ValueError):
        env.step("X")


def test_environment_truncation():
    env = WorldForgeEnv(max_steps=2)

    env.reset()
    _, _, _, truncated, _ = env.step("D")
    assert truncated is False

    _, _, _, truncated, _ = env.step("D")
    assert truncated is True


def test_player_stays_inside_boundaries():
    env = WorldForgeEnv()

    env.reset()

    for _ in range(100):
        observation, _, _, _, _ = env.step("D")

    assert observation["position"]["x"] <= env.max_x
    assert observation["position"]["y"] <= env.max_y