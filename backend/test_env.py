import pytest

from backend.env import WorldForgeEnv


@pytest.mark.parametrize(
    "action, expected_x, expected_y",
    [
        ("W", 610, 306),
        ("A", 586, 330),
        ("S", 610, 354),
        ("D", 634, 330),
    ],
)
def test_step_movement_actions(action, expected_x, expected_y):
    env = WorldForgeEnv()

    observation, reward, terminated, truncated, info = env.step(action)

    assert observation["position"]["x"] == expected_x
    assert observation["position"]["y"] == expected_y
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info["action"] == action
    assert info["moved"] is True


def test_reset_method():
    env = WorldForgeEnv()

    env.step("D")
    observation = env.reset()

    assert observation["position"]["x"] == 610
    assert observation["position"]["y"] == 330
    assert observation["step_count"] == 0


def test_reset_action():
    env = WorldForgeEnv()

    env.step("D")
    observation, reward, terminated, truncated, info = env.step("RESET")

    assert observation["position"]["x"] == 610
    assert observation["position"]["y"] == 330
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info["action"] == "RESET"
    assert info["moved"] is True


def test_invalid_action():
    env = WorldForgeEnv()

    with pytest.raises(ValueError):
        env.step("X")


def test_environment_truncation():
    env = WorldForgeEnv(max_steps=2)

    env.step("D")
    _, _, _, truncated, _ = env.step("D")

    assert truncated is True


def test_player_stays_inside_boundaries():
    env = WorldForgeEnv()

    for _ in range(100):
        observation, _, _, _, _ = env.step("D")

    assert observation["position"]["x"] <= env.max_x
    assert observation["position"]["y"] <= env.max_y