from dataclasses import dataclass
from typing import TypeAlias
import numpy as np
from numpy import typing as npt

Vec: TypeAlias = npt.NDArray[np.float64]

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
    