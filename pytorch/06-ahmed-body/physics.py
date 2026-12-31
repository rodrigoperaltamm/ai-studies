"""From coefficients to engineering quantities.

A coefficient has no unit: it describes the shape. The force also depends on the
size of the car, on its speed and on the air. These are known formulas, so the
network does not have to learn them.

The functions work with numbers and with tensors, in SI units.
"""

AIR_DENSITY = 1.2       # kg/m3, near 20 degrees Celsius
AIR_VISCOSITY = 1.5e-5  # m2/s, kinematic

# At this speed, the original body has the same Reynolds number in air as in the
# simulations (2.78 million). The coefficients can change with this number, so
# they are most reliable near this speed.
SPEED = 40.0  # m/s


def frontal_area(height_mm, width_mm):
    """Area of the car seen from the front, in m2: a rectangle, as in the dataset."""
    return (height_mm / 1000) * (width_mm / 1000)


def force(coefficient, area, speed=SPEED, density=AIR_DENSITY):
    """Drag or lift force, in N."""
    return 0.5 * density * speed**2 * coefficient * area


def drag_power(drag, speed=SPEED):
    """Power needed to overcome the drag force, in W."""
    return drag * speed


def reynolds_number(length_mm, speed=SPEED, viscosity=AIR_VISCOSITY):
    return speed * (length_mm / 1000) / viscosity
