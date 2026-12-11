class CalibrationError(RuntimeError):
    """A diagnosed input or calibration failure safe to report to the user."""


class InputError(CalibrationError):
    pass


class InsufficientData(CalibrationError):
    pass


class NumericalFailure(CalibrationError):
    pass
