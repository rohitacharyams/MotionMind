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


def test_quaternion_round_trip():
    from scipy.spatial.transform import Rotation
    from src.skill.retarget_vrm import mat_to_quat
    m = Rotation.random(40, random_state=0).as_matrix()
    q = mat_to_quat(m[:, None])[:, 0]
    assert np.allclose(Rotation.from_quat(q).as_matrix(), m, atol=1e-9)


def _tpose_body(T=3):
    from src.skill import skeletons as sk
    pos = {"mid_hip": (0, 1, 0), "l_hip": (.1, 1, 0), "r_hip": (-.1, 1, 0), "l_knee": (.1, .55, 0),
           "r_knee": (-.1, .55, 0), "l_ankle": (.1, .1, 0), "r_ankle": (-.1, .1, 0),
           "l_shoulder": (.2, 1.5, 0), "r_shoulder": (-.2, 1.5, 0), "l_elbow": (.5, 1.5, 0),
           "r_elbow": (-.5, 1.5, 0), "l_wrist": (.8, 1.5, 0), "r_wrist": (-.8, 1.5, 0), "nose": (0, 1.7, .1)}
    b = np.zeros((T, 14, 3))
    for n, v in pos.items():
        b[:, sk.BODY.index(n)] = v
    return b


def test_body_tpose_retargets_to_identity_and_arm_raise_rotates():
    from scipy.spatial.transform import Rotation
    from src.skill import skeletons as sk
    from src.skill.retarget_vrm import body_to_vrm
    b = _tpose_body()
    v = body_to_vrm(b, 30)
    for q in v["global"].values():
        assert np.allclose(q[0], [0, 0, 0, 1], atol=1e-6)
    b[:, sk.BODY.index("l_elbow")] = (.2, 1.8, 0)          # left upper arm straight up
    b[:, sk.BODY.index("l_wrist")] = (.2, 2.1, 0)
    q = v = body_to_vrm(b, 30)["global"]["leftUpperArm"][0]
    assert np.allclose(Rotation.from_quat(q).apply([1, 0, 0]), [0, 1, 0], atol=1e-6)


def test_mediapipe_grounding_restores_squat_depth():
    from src.skill import skeletons as sk
    w = np.zeros((2, 33, 3))
    w[:, [27, 28], 1] = [[0.9, 0.9], [0.5, 0.5]]           # y-down: ankles 0.9 m below hips, then 0.5 m (squat)
    b = sk.mediapipe_to_body(w)
    assert b[0, 0, 1] == pytest.approx(0.9) and b[1, 0, 1] == pytest.approx(0.5)

def _soma_standing(T=30, lean=0.0):
    from src.skill import skeletons as sk
    j = np.zeros((T, 77, 3))
    I = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
    for n in sk.SOMA77_NAMES:
        j[:, I[n]] = (0, 1.0, 0)
    for s, x in (("Left", .12), ("Right", -.12)):
        j[:, I[f"{s}Foot"]] = (x, .07, 0); j[:, I[f"{s}ToeBase"]] = (x, .01, .13); j[:, I[f"{s}ToeEnd"]] = (x, 0, .19)
        j[:, I[f"{s}Shin"]] = (x, .5, 0); j[:, I[f"{s}Leg"]] = (x, .95, 0)
        for n in (f"{s}Hand", f"{s}HandMiddleEnd"):
            j[:, I[n]] = (x * 2, 1.0, 0)
    for n in ("Hips", "Spine1", "Chest", "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm"):
        j[:, I[n], 2] += lean
    return j


def test_physics_standing_is_balanced_and_leaning_is_not():
    from src.skill import physics
    assert physics.check(_soma_standing())["balanced_pct"] == 100.0
    r = physics.check(_soma_standing(lean=0.6))
    assert r["balanced_pct"] == 0.0 and r["worst_overhang_m"] > 0.1   # upper body only leans, so COM moves ~0.35 m


def test_physics_detects_correct_and_moon_gravity():
    from src.skill import physics
    T, fps = 30, 30.0
    j = _soma_standing(T)
    t = np.arange(T) / fps
    for g, ok in ((9.81, True), (1.6, False)):
        jj = j.copy()
        jj[:, :, 1] += 0.5 + 2.0 * t[:, None] - 0.5 * g * t[:, None] ** 2   # whole body airborne, ballistic
        err = physics.check(jj)["gravity_error_m_s2"]
        assert (err < 0.5) == ok
