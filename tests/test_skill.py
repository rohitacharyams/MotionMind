import numpy as np
import pytest

from coach.physics_validator import validate_motion
from src.skill import feedback, kimodo_io, metrics, phases

FPS = 30.0
NAMES = ["root", "knee", "foot", "hand"]


def squat(T=90, depth=0.4, arm=0.0):
    """Toy 4-joint squat: root drops and rises; hand optionally offset."""
    t = np.linspace(0, 2 * np.pi, T)
    h = 1.0 - depth * (1 - np.cos(t)) / 2
    j = np.zeros((T, 4, 3))
    j[:, 0, 1] = h
    j[:, 1, 1] = h / 2
    j[:, 1, 2] = 0.1 * (1 - h)
    j[:, 2, 1] = 0.0
    j[:, 3, 1] = h + 0.3
    j[:, 3, 2] = 0.4 + arm
    return j


def test_mpjpe_zero_and_translation_invariant():
    j = squat()
    assert metrics.mpjpe(j, j) == 0
    assert metrics.mpjpe(j + 5.0, j) == pytest.approx(0, abs=1e-12)


def test_pa_mpjpe_removes_rotation_and_scale():
    j = squat()
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert metrics.pa_mpjpe(2 * j @ r.T + 1, j) == pytest.approx(0, abs=1e-9)


def test_skating_detects_sliding_foot():
    j = squat()
    assert metrics.foot_skating(j, [2], FPS) == pytest.approx(0)
    j[:, 2, 0] = np.arange(len(j)) * 0.05 / FPS         # 0.05 m/s slide
    assert metrics.foot_skating(j, [2], FPS) == pytest.approx(0.05, rel=1e-6)


def test_ground_penetration():
    j = squat()
    assert metrics.ground_penetration(j) == 0
    j[:, 2, 1] = -0.1
    assert metrics.ground_penetration(j) == pytest.approx(0.1 / 4)


def test_jitter_higher_with_noise():
    j = squat()
    noisy = j + np.random.default_rng(0).normal(0, 0.01, j.shape)
    assert metrics.jitter(noisy, FPS) > 10 * metrics.jitter(j, FPS)


def test_segment_finds_bottom_of_squat():
    j = squat(T=90)
    segs = phases.segment(j, FPS)
    assert segs[0][0] == 0 and segs[-1][1] == 90
    cuts = [s for s, _ in segs[1:]]
    assert any(abs(c - 45) <= 4 for c in cuts)


def test_compare_identical_and_time_warped():
    e = squat(T=90)
    assert feedback.compare(e, e, NAMES)["issues"] == []
    slow = squat(T=130)
    r = feedback.compare(slow, e, NAMES)
    assert r["issues"] == [] and r["similarity"] > 0.9


def test_compare_flags_the_wrong_joint():
    r = feedback.compare(squat(arm=-0.3), squat(), NAMES)
    assert r["issues"] and r["issues"][0]["joint"] == "hand"
    assert r["issues"][0]["direction"] == "-"


def test_kimodo_loader(tmp_path):
    p = tmp_path / "m.npz"
    np.savez(p, posed_joints=squat()[None].astype(np.float32),
             foot_contacts=np.ones((1, 90, 4)))
    m = kimodo_io.load_kimodo_npz(p)
    assert m.joints.shape == (90, 4, 3) and m.up == 1 and m.foot_contacts.all()
    bad = tmp_path / "bad.npz"
    np.savez(bad, other=np.zeros(3))
    with pytest.raises(ValueError):
        kimodo_io.load_kimodo_npz(bad)


def test_physics_validator_still_passes_rest_pose():
    rep = validate_motion(np.zeros((60, 24, 3)), np.zeros((60, 3)), fps=30)
    assert rep.passed
