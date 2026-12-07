from itertools import pairwise

import numpy as np

from state_estimation.types import Vec, Waypoint, Trajectory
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


def create_dubins_trajectory(waypoints: list[Waypoint], radius: float, speed: float, timestep: float) -> Trajectory:
    """Create a trajectory function that returns the state at a given timestep along a Dubins path through the specified waypoints.

    Args:
        waypoints (list[Waypoint]): A list of waypoints to pass through.
        radius (float): The minimum turning radius of the vehicle.
        speed (float): The speed of the vehicle.
        timestep (float): The time interval between each point in the path.

    Returns:
        Trajectory: A function that takes a timestep index and returns the state
            [px, vx, ax, py, vy, ay] as a (6 x 1) vector.

    The path is sampled at fixed time intervals; a final fractional interval is
    omitted so each returned index corresponds to exactly ``timestep`` seconds.
    """
    if radius <= 0 or speed <= 0 or timestep <= 0:
        raise ValueError("radius, speed, and timestep must be positive.")

    path_states = plan_dubins_path_through_waypoints(waypoints, radius, speed, timestep)
    path_distances = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(path_states[:2], axis=1), axis=0)))
    )
    unique_samples = np.concatenate(([True], np.diff(path_distances) > 0))
    path_states = path_states[:, unique_samples]
    path_distances = path_distances[unique_samples]

    step_size = speed * timestep
    distance_ratio = path_distances[-1] / step_size
    nearest_interval_count = int(np.rint(distance_ratio))
    if np.isclose(distance_ratio, nearest_interval_count, rtol=1e-12, atol=1e-12):
        interval_count = nearest_interval_count
    else:
        interval_count = int(np.floor(distance_ratio))
    sample_distances = np.arange(interval_count + 1, dtype=float) * step_size
    if np.isclose(sample_distances[-1], path_distances[-1]):
        sample_distances[-1] = path_distances[-1]

    positions = np.vstack(
        [
            np.interp(sample_distances, path_distances, path_states[axis])
            for axis in (0, 1)
        ]
    )
    headings = np.interp(sample_distances, path_distances, np.unwrap(path_states[2]))
    velocity_x = speed * np.cos(headings)
    velocity_y = speed * np.sin(headings)
    if sample_distances.size > 1:
        turn_rates = np.gradient(headings, timestep)
    else:
        turn_rates = np.zeros_like(headings)
    acceleration_x = -speed * turn_rates * np.sin(headings)
    acceleration_y = speed * turn_rates * np.cos(headings)
    trajectory_states = np.vstack(
        (positions[0], velocity_x, acceleration_x, positions[1], velocity_y, acceleration_y)
    )

    def trajectory_func(t: int) -> Vec:
        if t < 0 or t >= trajectory_states.shape[1]:
            raise ValueError(
                f"Timestep {t} is out of bounds for the trajectory with {trajectory_states.shape[1]} timesteps."
            )
        return trajectory_states[:, t].reshape((6, 1))

    return trajectory_func
