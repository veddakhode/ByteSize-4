import pytest

from backend.config import load_video_settings
from backend.video_track import PlayerWorldTrack


def test_default_video_settings():
    settings = load_video_settings({})

    assert settings.fps == 30
    assert settings.width == 1280
    assert settings.height == 720


def test_custom_video_settings():
    settings = load_video_settings({
        "WORLDFORGE_FPS": "60",
        "WORLDFORGE_WIDTH": "640",
        "WORLDFORGE_HEIGHT": "480",
    })

    assert settings.fps == 60
    assert settings.width == 640
    assert settings.height == 480


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("WORLDFORGE_FPS", "0"),
        ("WORLDFORGE_FPS", "-30"),
        ("WORLDFORGE_WIDTH", "0"),
        ("WORLDFORGE_WIDTH", "-640"),
        ("WORLDFORGE_HEIGHT", "0"),
        ("WORLDFORGE_HEIGHT", "-480"),
        ("WORLDFORGE_FPS", "abc"),
    ],
)
def test_invalid_video_settings(variable, value):
    with pytest.raises(ValueError):
        load_video_settings({variable: value})


def test_player_track_uses_environment_settings(monkeypatch):
    monkeypatch.setenv("WORLDFORGE_FPS", "60")
    monkeypatch.setenv("WORLDFORGE_WIDTH", "640")
    monkeypatch.setenv("WORLDFORGE_HEIGHT", "480")

    track = PlayerWorldTrack()

    assert track.fps == 60
    assert track.width == 640
    assert track.height == 480