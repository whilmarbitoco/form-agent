"""Exception types for form-agent."""


class FormAgentError(Exception):
    """Base exception for all form-agent errors."""


class ConfigurationError(FormAgentError):
    """Raised when configuration or profile data is missing or invalid."""
