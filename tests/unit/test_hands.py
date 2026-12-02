# project dependencies
from deepface.modules import hands


def _hand(raised):
    """
    Build 21 flat landmarks for a hand pointing up (y grows upwards here).
    raised: five booleans for thumb, index, middle, ring and pinky.
    """
    pts = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0, 0.0)  # wrist

    # thumb sticks out to the left when raised, folds over the palm when not
    pts[1] = (-1.0, 1.0, 0.0)
    pts[2] = (-2.0, 2.0, 0.0)
    if raised[0]:
        pts[3], pts[4] = (-3.0, 3.0, 0.0), (-4.0, 4.0, 0.0)
    else:
        pts[3], pts[4] = (-1.0, 3.0, 0.0), (0.5, 3.0, 0.0)

    for i, (mcp, pip, dip, tip) in enumerate(hands.FINGERS):
        x = -0.5 + i * 1.0
        pts[mcp] = (x, 4.0, 0.0)
        pts[pip] = (x, 6.0, 0.0)
        if raised[i + 1]:
            pts[dip], pts[tip] = (x, 7.5, 0.0), (x, 9.0, 0.0)
        else:
            # curled back down towards the palm
            pts[dip], pts[tip] = (x, 5.0, 1.5), (x, 3.5, 1.0)
    return pts


def test_open_hand_counts_five():
    assert hands.count_fingers(_hand([True] * 5)) == 5


def test_fist_counts_zero():
    assert hands.count_fingers(_hand([False] * 5)) == 0


def test_each_finger_is_read_on_its_own():
    for raised in (
        [False, True, False, False, False],
        [False, True, True, False, False],
        [True, False, False, False, False],
        [True, True, False, False, True],
        [False, True, True, True, True],
    ):
        assert hands.fingers_up(_hand(raised)) == raised
