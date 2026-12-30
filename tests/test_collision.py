"""Collision attribution rules (runtime/collision.py): R1 new contact, R2 excess over the zero-action baseline."""
import numpy as np

from libero_generator.runtime.collision import EXCESS_MM, classify


def test_within_limit_is_not_an_offender():
    assert classify(np.array([0.0, 0.4, 0.9]), np.zeros(3), {}) is None


def test_same_as_baseline_is_scene():
    d = np.linspace(0, 2.2, 200)                                       # an object sliding off a rim by itself
    c = classify(d[:120], d, {})
    assert c["cause"] == "scene" and c["rule"] == "baseline" and c["first_over_mm_step"] > 0


def test_new_contact_is_robot_even_without_excess():
    d = np.linspace(0, 2.0, 50)
    assert classify(d, d, {"gripper0_finger1": 12})["cause"] == "robot"


def test_excess_over_baseline_is_robot():
    base = np.linspace(0, 1.0, 50)
    c = classify(base + 2 * EXCESS_MM, base, {})
    assert c["cause"] == "robot" and c["rule"] == "R2 excess"


def test_small_excess_is_scene():
    base = np.linspace(0, 3.0, 50)
    assert classify(base + 0.5 * EXCESS_MM, base, {})["cause"] == "scene"
