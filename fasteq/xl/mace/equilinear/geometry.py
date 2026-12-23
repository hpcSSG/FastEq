import numpy as np

CELLS = {
    10000: (10, 10, 20),
    20000: (10, 16, 25),
    30000: (15, 16, 25),
    40000: (20, 20, 20),
    60000: (20, 20, 30),
    80000: (20, 20, 40),
    100000: (20, 25, 40),
}

WATER = {
    3 * x * y * z: (x, y, z)
    for x, y, z in [
        (14, 15, 16),
        (16, 20, 21),
        (20, 20, 25),
        (20, 24, 28),
        (25, 25, 32),
        (28, 30, 32),
        (30, 32, 35),
    ]
}


def geometry(n, water=False):
    if water:
        from scipy.spatial.transform import Rotation

        reps = WATER[n]
        a = (18.01528 / 0.602214076 / 0.997) ** (1 / 3)
        origin = (np.indices(reps).reshape(3, -1).T + 0.5) * a
        angle = np.radians(104.52)
        uv = np.array([[0, 0, 0], [1, 0, 0], [np.cos(angle), np.sin(angle), 0]]) * 0.9572
        rot = Rotation.random(len(origin), random_state=17).as_matrix()
        pos = (origin[:, None, :] + uv @ rot).reshape(-1, 3)
        return np.tile([8, 1, 1], len(origin)), pos, np.array(reps) * a
    reps = CELLS[n]
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    pos = (np.indices(reps).reshape(3, -1).T[:, None, :] + basis).reshape(-1, 3) * 3.905
    pos += np.random.default_rng(17).normal(0, 0.01, pos.shape)
    return np.tile([38, 22, 8, 8, 8], n // 5), pos, np.array(reps) * 3.905
