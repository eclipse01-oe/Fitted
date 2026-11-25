import numpy as np

def mesh_height(vertices: np.ndarray) -> float:
    """
    Calculate the height of the reconstructed SMPL body
    from the vertical extent of the mesh.
    """

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(
            "vertices must have shape (N, 3)"
        )

    return float(vertices[:, 1].max()- vertices[:, 1].min())



def height_scale(
    vertices: np.ndarray,
    real_height: float,
) -> float:
    """
    Calculate the conversion factor from SMPL model units
    to real-world measurement units.

    real_height should be supplied in the desired unit,
    e.g. centimeters.
    """

    model_height = mesh_height(vertices)

    if model_height <= 0:
        raise ValueError(
            "Invalid mesh height."
        )

    if real_height <= 0:
        raise ValueError(
            "real_height must be greater than zero."
        )

    return float(real_height / model_height)