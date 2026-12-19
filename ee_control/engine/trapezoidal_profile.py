"""Online trapezoidal motion profile in any number of dimensions.

The setpoint chases a goal that may move at any time: it accelerates at a bounded
rate, cruises at a bounded speed and brakes so that it stops exactly on the goal.
Changing direction mid-motion blends the velocity instead of stopping first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class ProfileLimits:
    max_speed: float
    max_acceleration: float


@dataclass(frozen=True)
class ProfileState:
    position: np.ndarray
    velocity: np.ndarray
    goal: np.ndarray


def restingProfile(position: np.ndarray | list[float]) -> ProfileState:
    resting_position = np.array(position, dtype=float)
    return ProfileState(
        position=resting_position,
        velocity=np.zeros_like(resting_position),
        goal=resting_position.copy(),
    )


def isProfileResting(state: ProfileState) -> bool:
    return bool(np.array_equal(state.position, state.goal) and not np.any(state.velocity))


def brakingDistance(limits: ProfileLimits) -> float:
    return limits.max_speed**2 / (2.0 * limits.max_acceleration)


def retargetProfile(state: ProfileState, goal: np.ndarray, max_lead: float) -> ProfileState:
    lead = limitNorm(np.asarray(goal, dtype=float) - state.position, max_lead)
    return ProfileState(position=state.position, velocity=state.velocity, goal=state.position + lead)


def brakeProfile(state: ProfileState, limits: ProfileLimits) -> ProfileState:
    """Head for the nearest point it can stop at, straight ahead."""
    speed = float(np.linalg.norm(state.velocity))
    braking_distance = brakingDistance(replace(limits, max_speed=speed))
    return replace(state, goal=state.position + unitVector(state.velocity) * braking_distance)


def advanceProfile(state: ProfileState, limits: ProfileLimits, dt: float) -> ProfileState:
    if canSettleOnGoal(state, limits, dt):
        return restingProfile(state.goal)
    return moveWithVelocity(state, nextVelocity(state, limits, dt), dt)


def canSettleOnGoal(state: ProfileState, limits: ProfileLimits, dt: float) -> bool:
    settle_distance = 0.5 * limits.max_acceleration * dt * dt
    settle_speed = limits.max_acceleration * dt
    distance = float(np.linalg.norm(state.goal - state.position))
    speed = float(np.linalg.norm(state.velocity))
    return distance <= settle_distance and speed <= settle_speed


def moveWithVelocity(state: ProfileState, velocity: np.ndarray, dt: float) -> ProfileState:
    return ProfileState(position=state.position + velocity * dt, velocity=velocity, goal=state.goal)


def nextVelocity(state: ProfileState, limits: ProfileLimits, dt: float) -> np.ndarray:
    max_velocity_change = limits.max_acceleration * dt
    velocity_change = approachVelocity(state, limits, dt) - state.velocity
    return state.velocity + limitNorm(velocity_change, max_velocity_change)


def approachVelocity(state: ProfileState, limits: ProfileLimits, dt: float) -> np.ndarray:
    offset = state.goal - state.position
    distance = float(np.linalg.norm(offset))
    return unitVector(offset) * approachSpeed(distance, limits, dt)


def approachSpeed(distance: float, limits: ProfileLimits, dt: float) -> float:
    return min(limits.max_speed, discreteBrakingSpeed(distance, limits.max_acceleration, dt))


def discreteBrakingSpeed(distance: float, max_acceleration: float, dt: float) -> float:
    """Fastest speed from which braking by max_acceleration * dt per tick lands exactly on the goal.

    Braking from speed v covers dt * (v + (v - q) + ... + (v - k*q)) with q = max_acceleration * dt
    and k whole braking ticks; solving that sum for v makes the profile stop without overshoot.
    """
    speed_quantum = max_acceleration * dt
    whole_braking_ticks = math.floor(math.sqrt(0.25 + 2.0 * distance / (speed_quantum * dt)) - 0.5)
    triangular_number = whole_braking_ticks * (whole_braking_ticks + 1) / 2.0
    return (distance / dt + speed_quantum * triangular_number) / (whole_braking_ticks + 1)


def unitVector(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        return np.zeros_like(vector)
    return vector / length


def limitNorm(vector: np.ndarray, max_norm: float) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length <= max_norm:
        return vector
    return vector * (max_norm / length)
