import numpy as np

from state_estimation.types import Vec, EPSILON


def compute_cv_model(timestep: float, spectral_density: float) -> tuple[Vec, Vec]:
    """Compute the Constant Velocity (CV) model matrices.
    The state vector is assumed to be [px, vx, ax, py, vy, ay]^T, where px and py are the positions in x and y, vx and vy are the velocities in x and y, and ax and ay are the accelerations in x and y.
    
    Args:
        timestep (float): The time interval between timesteps.
        spectral_density (float): The spectral density of the process noise.
    
    Returns:
        stm (Vec): A 6x6 matrix representing the state transition matrix
        pnc (Vec): A 6x6 matrix representing the process noise covariance
    """

    dt = timestep
    q = spectral_density

    # Compute the state transition matrix
    stm = np.zeros((6, 6))
    stm[0, 0] = 1
    stm[0, 1] = dt
    stm[1, 1] = 1
    stm[3, 3] = 1
    stm[3, 4] = dt
    stm[4, 4] = 1

    # Compute the process noise covariance
    pnc = np.zeros((6, 6))
    pnc[0, 0] = dt**2/3
    pnc[0, 1] = dt/2
    pnc[1, 0] = dt/2
    pnc[1, 1] = 1
    pnc[3, 3] = dt**2/3
    pnc[3, 4] = dt/2
    pnc[4, 3] = dt/2
    pnc[4, 4] = 1
    pnc = pnc * q * dt

    return stm, pnc


def compute_ca_model(timestep: float, spectral_density: float) -> tuple[Vec, Vec]:
    """Compute the Constant Acceleration (CA) model matrices.
    The state vector is assumed to be [px, vx, ax, py, vy, ay]^T, where px and py are the positions in x and y, vx and vy are the velocities in x and y, and ax and ay are the accelerations in x and y.
    
    Args:
        timestep (float): The time interval between timesteps.
        spectral_density (float): The spectral density of the process noise.

    Returns:
        stm (Vec): A 6x6 matrix representing the state transition matrix
        pnc (Vec): A 6x6 matrix representing the process noise covariance
    """

    dt = timestep
    q = spectral_density

    # Compute the state transition matrix
    stm = np.zeros((6, 6))
    stm[0, 0] = 1
    stm[0, 1] = dt
    stm[0, 2] = dt**2/2
    stm[1, 1] = 1
    stm[1, 2] = dt
    stm[2, 2] = 1
    stm[3, 3] = 1
    stm[3, 4] = dt
    stm[3, 5] = dt**2/2
    stm[4, 4] = 1
    stm[4, 5] = dt
    stm[5, 5] = 1

    # Compute the process noise covariance
    pnc = np.zeros((6, 6))
    pnc[2, 2] = 1
    pnc[5, 5] = 1
    pnc = pnc * dt * q

    return stm, pnc


def compute_position_measurement_model(std_dev: float) -> tuple[Vec, Vec]:
    """Compute the measurement model matrices for position measurements.
    The measurement matrix transforms the state vector [px, vx, ax, py, vy, ay]^T to the measurement vector [px, py]^T.

    Args:
        std_dev (float): The standard deviation of the measurement noise.

    Returns:
        mm (Vec): A 2x6 matrix representing the measurement matrix
        mnc (Vec): A 2x2 matrix representing the measurement noise covariance
    """

    sigma_sq = std_dev**2

    # Compute the measurement matrix
    mm = np.zeros((2, 6))
    mm[0, 0] = 1
    mm[1, 3] = 1

    # Compute the measurement noise covariance matrix
    mnc = np.zeros((2, 2))
    mnc[0, 0] = sigma_sq
    mnc[1, 1] = sigma_sq

    return mm, mnc


def estimate_turn_rate(state_estimate: Vec) -> float:
    """Estimate the turn rate from the filtered state estimate.
    The state estimate vector is [px, vx, ax, py, vy, ay]^T.

    Args:
        state_estimate (Vec): The filtered state estimate vector (6 x 1).

    Returns:
        float: The estimated turn rate in radians per second.
    """
    _, vx, ax, _, vy, ay = state_estimate.flatten()
    speed_sq = vx**2 + vy**2
    if speed_sq < EPSILON:
        return 0.0  # Avoid division by zero; assume no turn if speed is zero
    turn_rate = (vx * ay - vy * ax) / speed_sq
    return turn_rate


def compute_ct_model(turn_rate_rad: float, timestep: float, spectral_density: float) -> tuple[Vec, Vec]:
    """Compute the Coordinated Turn (CT) model matrices.
    The state vector is assumed to be [px, vx, ax, py, vy, ay]^T, where px and py are the positions in x and y, vx and vy are the velocities in x and y, and ax and ay are the accelerations in x and y.

    Args:
        turn_rate_rad (float): The turn rate in radians per second.
        timestep (float): The time interval between timesteps.
        spectral_density (float): The spectral density of the process noise.
    
    Returns:
        stm (Vec): A 6x6 matrix representing the state transition matrix
        pnc (Vec): A 6x6 matrix representing the process noise covariance
    """
    if abs(turn_rate_rad) < EPSILON:
        # If turn rate is zero, fall back to the constant acceleration model
        return compute_ca_model(timestep=timestep, spectral_density=spectral_density)

    theta = turn_rate_rad*timestep
    c = np.cos(theta)
    s = np.sin(theta)
    w = turn_rate_rad
    w_sq = w**2
    dt = timestep
    q = spectral_density

    # Compute the state transition matrix
    stm = np.zeros((6, 6))
    stm[0, 0] = 1
    stm[0, 1] = dt
    stm[0, 2] = (1 - c)/w_sq
    stm[0, 5] = (s - theta)/w_sq
    stm[1, 1] = 1
    stm[1, 2] = s/w
    stm[1, 5] = (c-1)/w
    stm[2, 2] = c
    stm[2, 5] = -s
    stm[3, 2] = (theta - s)/w_sq
    stm[3, 3] = 1
    stm[3, 4] = dt
    stm[3, 5] = (1-c)/w_sq
    stm[4, 2] = (1-c)/w
    stm[4, 4] = 1
    stm[4, 5] = s/w
    stm[5, 2] = s
    stm[5, 5] = c

    # Compute the process noise covariance
    pnc = np.zeros((6, 6))
    pnc[2, 2] = 1
    pnc[5, 5] = 1
    pnc = pnc * dt * q

    return stm, pnc
