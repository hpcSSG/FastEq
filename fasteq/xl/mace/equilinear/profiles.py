"""Measured H100 routes, ordered as A0 forward, A1 forward, A1 dx, A0 dx."""

_H100 = {
    "off": {10080: (0, 0, 2, 0), 20160: (7, 0, 2, 6), 40320: (7, 0, 2, 6), 60000: (7, 2, 2, 6),},
    "omat": {10000: (0, 0, 2, 6), 20000: (7, 0, 2, 6), 40000: (7, 2, 2, 6), 60000: (7, 2, 2, 6),},
}


def measured_route(model, atoms):
    """Return an exact measured route for the benchmark compositions."""
    try:
        return _H100[model][atoms]
    except KeyError as error:
        raise ValueError("No measured H100 profile. Recalibrate or try A1_DX.") from error
