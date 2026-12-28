import pytest

from backend.main import (
    DEFAULT_ALLOWED_ORIGINS,
    load_allowed_origins,
)


def test_cors_uses_default_origins():
    assert load_allowed_origins({}) == DEFAULT_ALLOWED_ORIGINS


def test_cors_loads_single_custom_origin():
    settings = {"WORLDFORGE_ORIGINS": "https://example.com"}

    assert load_allowed_origins(settings) == [
        "https://example.com"
    ]


def test_cors_loads_multiple_origins():
    settings = {
        "WORLDFORGE_ORIGINS":
        "https://example.com, https://app.example.com"
    }

    assert load_allowed_origins(settings) == [
        "https://example.com",
        "https://app.example.com",
    ]


def test_cors_removes_spaces_and_empty_entries():
    settings = {
        "WORLDFORGE_ORIGINS":
        " https://example.com, , https://app.example.com "
    }

    assert load_allowed_origins(settings) == [
        "https://example.com",
        "https://app.example.com",
    ]


def test_cors_uses_defaults_for_empty_value():
    assert load_allowed_origins({
        "WORLDFORGE_ORIGINS": "  "
    }) == DEFAULT_ALLOWED_ORIGINS


def test_cors_rejects_wildcard_origin():
    with pytest.raises(ValueError):
        load_allowed_origins({
            "WORLDFORGE_ORIGINS": "*"
        })