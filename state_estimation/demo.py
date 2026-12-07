import numpy as np

from state_estimation.types import Waypoint
from state_estimation.models import compute_ca_model, compute_cv_model, compute_ct_model, compute_position_measurement_model, estimate_turn_rate
from state_estimation.imm import imm_update
from state_estimation.trajectory import create_dubins_trajectory_func


def demo_imm_sim() -> None:

    rng = np.random.default_rng(seed=42)

    # Matrix Dimensions
    n = 6  # State
    m = 2  # Measurement
    r = 3  # Number of models

    # Sim parameters
    timestep=0.1
    num_timesteps = 100

    # Dubins trajectory parameters
    waypoints = [
        Waypoint(x=0.0, y=0.0, yaw=0.0),
        Waypoint(x=10.0, y=10.0, yaw=np.pi / 4),
        Waypoint(x=20.0, y=0.0, yaw=0.0),
    ]
    radius=1.0
    speed=1.0

    # Initial Conditions
    initial_states = np.zeros((n, r))
    for i in range(r):
        initial_states[:, i] = np.zeros((n,))
    initial_covariances = np.zeros((n, n, r)) 
    for i in range(r):
        initial_covariances[:, :, i] = np.zeros((n, n))
        # initial_covariances[:, :, i] = np.eye(n)
    initial_model_probs = np.array([1/3, 1/3, 1/3])  # Initial model probabilities (3,)

    # Mode transition probabilities
    mode_transition_probs = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])  # Mode transition probabilities (3 x 3)

    # Model parameters
    spectral_density_cv = 0.1
    spectral_density_ca = 0.1
    spectral_density_ct = 0.1
    measurement_stddev = 0.5

    # Generate a trajectory for the vehicle
    trajectory = create_dubins_trajectory_func(waypoints, radius, speed, timestep)

    # Compute time-invariant models once and reuse them for each timestep
    F_CV, Q_CV = compute_cv_model(timestep=timestep, spectral_density=spectral_density_cv)
    F_CA, Q_CA = compute_ca_model(timestep=timestep, spectral_density=spectral_density_ca)
    H, R = compute_position_measurement_model(std_dev=measurement_stddev)

    # Initialize arrays to hold results
    state_estimates = np.zeros((n, num_timesteps))
    covariances = np.zeros((n, n, num_timesteps))
    measurements = np.zeros((m, num_timesteps))
    true_states = np.zeros((n, num_timesteps))

    # Set initial values
    current_states = initial_states
    current_covariances = initial_covariances
    current_model_probs = initial_model_probs

    # Recursively get measurements and perform IMM updates
    for k in range(num_timesteps):
        # Get the true state and measurement at this timestep
        true_state = trajectory(k)
        measurement = H@true_state + rng.multivariate_normal(mean=np.zeros(R.shape[0]), cov=R)

        # Store the true state and measurement
        true_states[:, k] = true_state.flatten()
        measurements[:, k] = measurement.flatten()

        # Get the model matrices for this timestep
        state_transition_matrices = np.zeros((n, n, r))
        process_noise_covariances = np.zeros((n, n, r))
        measurement_matrices = np.zeros((m, n, r))
        measurement_covariances = np.zeros((m, m, r))
        for i in range(r):
            if i == 0:
                F = F_CV
                Q = Q_CV
            elif i == 1:
                F = F_CA
                Q = Q_CA
            else:
                # For the coordinated turn model, the state transition matrix depends on estimated turn rate
                if k == 0:
                    turn_rate = 0.0
                else:
                    turn_rate = estimate_turn_rate(state_estimate=state_estimates[:, k-1])
                F, Q = compute_ct_model(turn_rate_rad=turn_rate, timestep=timestep, spectral_density=spectral_density_ct)
            state_transition_matrices[:, :, i] = F
            process_noise_covariances[:, :, i] = Q
            measurement_matrices[:, :, i] = H
            measurement_covariances[:, :, i] = R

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
        state_estimates[:, k] = imm_result.combined_state.flatten()
        covariances[:, :, k] = imm_result.combined_covariance
