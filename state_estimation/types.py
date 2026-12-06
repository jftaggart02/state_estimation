"""This module defines the data structures used in the IMM filter and simulation."""

from dataclasses import dataclass
from typing import TypeAlias, Protocol
import numpy as np
from numpy import typing as npt

Vec: TypeAlias = npt.NDArray[np.float64]


@dataclass
class Waypoint:
    x: float
    y: float
    yaw: float


@dataclass
class ImmResult:
    """Dataclass to hold the results of the IMM update.

    Attributes:
        states (Vec): State estimate for each model (n x r matrix)
        covariances (Vec): Covariance of the state estimate for each model (n x n x r matrix)
        model_probabilities (Vec): Updated model probabilities (r vector)
        combined_state (Vec): Combined state estimate (n vector)
        combined_covariance (Vec): Combined covariance (n x n matrix)
    """

    states: Vec
    covariances: Vec
    model_probabilities: Vec
    combined_state: Vec
    combined_covariance: Vec


@dataclass
class ModelSnapshot:
    """Dataclass to hold the model matrices at a given timestep.
    
    Attributes:
        state_transition_matrix (Vec): The state transition matrix at the current timestep (n x n matrix)
        process_noise_covariance (Vec): The process noise covariance matrix at the current timestep (n x n matrix)
        measurement_matrix (Vec): The measurement matrix at the current timestep (m x n matrix)
        measurement_covariance (Vec): The measurement covariance matrix at the current timestep (m x m matrix)
    """
    state_transition_matrix: Vec
    process_noise_covariance: Vec
    measurement_matrix: Vec
    measurement_covariance: Vec


@dataclass
class ImmSimResult:
    """Dataclass to hold the results of an IMM simulation. Let N denote the total number of timesteps in the sim.
    
    Attributes:
        state_estimates (Vec): Combined state estimates for each timestep from 1 to N (n x N matrix)
        covariances (Vec): Combined covariances for each timestep from 1 to N (n x n x N matrix)
        measurements (Vec): Measurements received for each timestep from 1 to N (m x N matrix)
        true_states (Vec): True states for each timestep from 1 to N (n x N matrix)
    """

    state_estimates: Vec
    covariances: Vec
    measurements: Vec
    true_states: Vec


class MeasurementFunc(Protocol):
    def __call__(self, state: Vec) -> Vec:
        """A function that maps a state (n x 1 vector) to a measurement (m x 1 vector)."""


class TrajectoryFunc(Protocol):
    def __call__(self, timestep: int) -> Vec:
        """A function that maps a timestep to a state (n x 1 vector)."""


class ModelFunc(Protocol):
    def __call__(self, timestep: int) -> ModelSnapshot:
        """A function that outputs the model matrices at a given timestep."""
