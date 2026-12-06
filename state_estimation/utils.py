"""This module contains utility functions for the state estimation package."""

from state_estimation.types import Vec


def validate_array_shape(array: Vec, desired_dim: list[int], label: str = "array") -> None:
    """Validate the dimensions of a numpy array.

    Args:
        array (Vec): The array to validate.
        desired_dim (list[int]): The desired dimensions of the array.
        label (str, optional): A label for the array. Defaults to "array".

    Raises:
        ValueError: If the dimensions of the array do not match the desired dimensions.
    """
    if array.shape != tuple(desired_dim):
        raise ValueError(f"Invalid shape for {label}! Got {array.shape}, expected {tuple(desired_dim)}")