"""Named poses of the whole arm, as joint angles in degrees (0 is the middle of a joint's calibrated range).

Straight joint-space moves to either pose, from anywhere the hand can steer to, were checked in
simulation to stay clear of the table the base stands on and of the arm itself, with the gripper not turned.
Neither pose names the wrist roll: the gripper keeps the turn it has.
"""

from __future__ import annotations

READY_ARM = {"shoulder_pan": 0.0, "shoulder_lift": -10.0, "elbow_flex": 10.0, "wrist_flex": 90.0}
"""Gripper pointing straight down from a wrist 0.24 m high, its fingertips 0.08 m above the table. They cannot be
much higher: the wrist bends 95 deg at most, so raising the forearm any further tilts the gripper forward."""

FOLDED_ARM = {"shoulder_pan": 0.0, "shoulder_lift": -98.0, "elbow_flex": 90.0, "wrist_flex": 50.0}
"""Links stacked over the base, gripper tucked down in front of it. Short of the joint limits, where the motors
would strain, and tilted no further: a tighter wrist would press the gripper into the table."""
