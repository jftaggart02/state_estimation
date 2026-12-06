from itertools import pairwise

import numpy as np

from state_estimation.sim import run_imm_simulation
from state_estimation.types import Waypoint, Vec, TrajectoryFunc, MeasurementFunc, ModelFunc
from state_estimation.dubins import plan_dubins_path


def plan_dubins_path_through_waypoints(waypoints: list[Waypoint], radius: float, speed: float, timestep: float) -> Vec:
    """Plan a dubins path through a sequence of waypoints.
    
    Args:
        waypoints (list[Waypoint]): A list of waypoints to pass through.
        radius (float): The minimum turning radius of the vehicle.
        speed (float): The speed of the vehicle.
        timestep (float): The time interval between each point in the path.

    Returns:
        Vec: (3 x N) matrix of states along the path. Each column contains the state [x, y, yaw] at a given timestep. N is the total number of timesteps in the path.
    """

    curvature = 1.0 / radius
    step_size = speed * timestep  # step size in meters per timestep

    # Plan the Dubins path through each pair of waypoints and concatenate the results
    path_states = []
    for p1, p2 in pairwise(waypoints):
        x_list, y_list, yaw_list, _, _ = plan_dubins_path(
            s_x=p1.x,
            s_y=p1.y,
            s_yaw=p1.yaw,
            g_x=p2.x,
            g_y=p2.y,
            g_yaw=p2.yaw,
            curvature=curvature,
            step_size=step_size,
        )
        for x, y, yaw in zip(x_list, y_list, yaw_list):
            path_states.append([x, y, yaw])

    return np.array(path_states).T


def create_dubins_trajectory_func(waypoints: list[Waypoint], radius: float, speed: float, timestep: float) -> TrajectoryFunc:
    """Create a trajectory function that returns the state at a given timestep along a Dubins path through the specified waypoints.

    Args:
        waypoints (list[Waypoint]): A list of waypoints to pass through.
        radius (float): The minimum turning radius of the vehicle.
        speed (float): The speed of the vehicle.
        timestep (float): The time interval between each point in the path.

    Returns:
        TrajectoryFunc: A function that takes a timestep index and returns the state [x, y, yaw] at that timestep.
    """

    path_states = plan_dubins_path_through_waypoints(waypoints, radius, speed, timestep)

    def trajectory_func(t: int) -> Vec:
        if t < 0 or t >= path_states.shape[1]:
            raise ValueError(f"Timestep {t} is out of bounds for the trajectory with {path_states.shape[1]} timesteps.")
        return path_states[:, t]

    return trajectory_func


def create_measurement_func(measurement_matrix: Vec, measurement_noise_covariance: Vec) -> MeasurementFunc:
    """Create a measurement function that maps a state to a measurement.

    Args:
        measurement_matrix (Vec): The measurement matrix (m x n).
        measurement_noise_covariance (Vec): The measurement noise covariance matrix (m x m).

    Returns:
        MeasurementFunc: A function that takes a state and returns a measurement.
    """

    def measurement_func(state: Vec) -> Vec:
        mean_measurement = measurement_matrix @ state
        noise = np.random.multivariate_normal(mean=np.zeros(measurement_noise_covariance.shape[0]), cov=measurement_noise_covariance)
        return mean_measurement + noise

    return measurement_func


def demo_imm_sim() -> None:

    rng = np.random.default_rng(seed=42)

    # Create Dubins trajectory function
    waypoints = [
        Waypoint(x=0.0, y=0.0, yaw=0.0),
        Waypoint(x=10.0, y=10.0, yaw=np.pi / 4),
        Waypoint(x=20.0, y=0.0, yaw=0.0),
    ]
    RADIUS=1.0
    SPEED=1.0
    TIMESTEP=0.1
    trajectory_func = create_dubins_trajectory_func(waypoints, RADIUS, SPEED, TIMESTEP)
