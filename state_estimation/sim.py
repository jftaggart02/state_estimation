"""This module contains functions for simulating the IMM filter."""

import numpy as np

from state_estimation.types import ImmSimResult, Vec, MeasurementFunc, TrajectoryFunc, ModelFunc
from state_estimation.imm import imm_update
from state_estimation.utils import validate_array_shape


def run_imm_simulation(
    initial_states: Vec,
    initial_covariances: Vec,
    initial_model_probs: Vec,
    mode_transition_probs: Vec,
    trajectory_func: TrajectoryFunc,
    measurement_func: MeasurementFunc,
    model_funcs: list[ModelFunc],
    num_timesteps: int,
) -> ImmSimResult:
    """Run a simulation of the IMM filter. Let r denote the number of models, n denote the dimension of the state vector, and m denote the dimension of the measurement vector.
    
    Attributes:
        initial_states (Vec): Previous state estimates for each model (n x r matrix)
        initial_covariances (Vec): Previous state estimate covariance matrices for each model (n x n x r matrix)
        initial_model_probs (Vec): Initial model probabilities (r vector)
        mode_transition_probs (Vec): Mode transition probability matrix (r x r matrix)
        trajectory_func (TrajectoryFunc): A function that maps a timestep index to a state (n x 1 vector)
        measurement_func (MeasurementFunc): A function that maps a state (n x 1 vector) to a measurement (m x 1 vector)
        model_funcs (list[ModelFunc]): A list of r functions that each map a timestep to model matrices (state transition, process noise covariance, measurement matrix, measurement covariance)
        num_timesteps (int): The number of timesteps to simulate

    Returns:
        ImmSimResult: A dataclass containing the results of the simulation, including combined state estimates, covariances, measurements, and true states for each timestep.
    """

    # Validate input shapes
    r = initial_states.shape[1]
    n = initial_states.shape[0]
    m = measurement_func(initial_states[:, 0]).shape[0]

    validate_array_shape(initial_states, [n, r], "initial_states")
    validate_array_shape(initial_covariances, [n, n, r], "initial_covariances")
    validate_array_shape(initial_model_probs, [r], "initial_model_probs")
    validate_array_shape(mode_transition_probs, [r, r], "mode_transition_probs")

    dummy_state = trajectory_func(0)
    validate_array_shape(dummy_state, [n], "trajectory_func output")
    dummy_measurement = measurement_func(dummy_state)
    validate_array_shape(dummy_measurement, [m], "measurement_func output")

    for i, model_func in enumerate(model_funcs):
        model_snapshot = model_func(0)
        validate_array_shape(model_snapshot.state_transition_matrix, [n, n], f"model_funcs[{i}].state_transition_matrix")
        validate_array_shape(model_snapshot.process_noise_covariance, [n, n], f"model_funcs[{i}].process_noise_covariance")
        validate_array_shape(model_snapshot.measurement_matrix, [m, n], f"model_funcs[{i}].measurement_matrix")
        validate_array_shape(model_snapshot.measurement_covariance, [m, m], f"model_funcs[{i}].measurement_covariance")

    # Initialize arrays to hold results
    state_estimates = np.zeros((n, num_timesteps))
    covariances = np.zeros((n, n, num_timesteps))
    measurements = np.zeros((m, num_timesteps))
    true_states = np.zeros((n, num_timesteps))

    # Set initial values
    current_states = initial_states
    current_covariances = initial_covariances
    current_model_probs = initial_model_probs

    for t in range(num_timesteps):
        # Get the true state and measurement at this timestep
        true_state = trajectory_func(t)
        measurement = measurement_func(true_state)

        # Store the true state and measurement
        true_states[:, t] = true_state.flatten()
        measurements[:, t] = measurement.flatten()

        # Get the model matrices for this timestep
        state_transition_matrices = np.zeros((n, n, r))
        process_noise_covariances = np.zeros((n, n, r))
        measurement_matrices = np.zeros((m, n, r))
        measurement_covariances = np.zeros((m, m, r))
        for i in range(r):
            model_snapshot = model_funcs[i](t)
            state_transition_matrices[:, :, i] = model_snapshot.state_transition_matrix
            process_noise_covariances[:, :, i] = model_snapshot.process_noise_covariance
            measurement_matrices[:, :, i] = model_snapshot.measurement_matrix
            measurement_covariances[:, :, i] = model_snapshot.measurement_covariance

        # Perform the IMM update
        imm_result = imm_update(
            current_states,
            current_covariances,
            mode_transition_probs,
            current_model_probs,
            measurement,
            state_transition_matrices,
            process_noise_covariances,
            measurement_matrices,
            measurement_covariances
        )
        current_states = imm_result.states
        current_covariances = imm_result.covariances
        current_model_probs = imm_result.model_probabilities

        # Store the combined state estimate and covariance
        state_estimates[:, t] = imm_result.combined_state.flatten()
        covariances[:, :, t] = imm_result.combined_covariance
