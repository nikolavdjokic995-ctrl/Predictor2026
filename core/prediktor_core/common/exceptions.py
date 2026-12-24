class PrediktorError(Exception):
    """Expected, reportable core error."""

class ConfigurationError(PrediktorError): pass
class InputVerificationError(PrediktorError): pass
class GridMismatchError(InputVerificationError): pass
class InvalidClassError(InputVerificationError): pass
class TemporalInputError(InputVerificationError): pass
class MissingDataError(InputVerificationError): pass
class NumericalError(PrediktorError): pass
class InvariantViolationError(PrediktorError): pass
class ResourceError(PrediktorError): pass
class CheckpointError(PrediktorError): pass
class IntegrityError(PrediktorError): pass
class NotImplementedStageError(PrediktorError): pass
