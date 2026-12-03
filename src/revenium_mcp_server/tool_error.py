"""The structured error every tool answer carries, and its error codes.

A leaf module: the client raises ``ToolError`` subclasses of its own, and the
tool layer (``common/error_handling.py``) re-exports both names.
"""

from typing import Any, Dict, List, Optional


# Error code constants for structured error responses
class ErrorCodes:
    """Standardized error codes for consistent error handling across all tools."""

    # Validation errors
    VALIDATION_ERROR = "VALIDATION_ERROR"
    MISSING_PARAMETER = "MISSING_PARAMETER"
    INVALID_VALUE = "INVALID_VALUE"
    INVALID_FORMAT = "INVALID_FORMAT"
    INVALID_PARAMETER = "INVALID_PARAMETER"
    BUSINESS_RULE_VIOLATION = "BUSINESS_RULE_VIOLATION"

    # API errors
    API_ERROR = "API_ERROR"
    API_TIMEOUT = "API_TIMEOUT"
    API_RATE_LIMIT = "API_RATE_LIMIT"
    API_AUTHENTICATION = "API_AUTHENTICATION"
    API_AUTHORIZATION = "API_AUTHORIZATION"

    # Auth-shape envelope (401-equivalent) — BACK-1270 #9
    # Used by common/auth_response_envelope.py to wrap AuthenticationError at
    # the client boundary so callers see a structured 401-shape error instead
    # of the raw "REVENIUM_API_KEY environment variable is required" message.
    UNAUTHORIZED = "UNAUTHORIZED"
    AUTH_SCOPE_UNRESOLVED = "AUTH_SCOPE_UNRESOLVED"

    # UCM errors
    UCM_ERROR = "UCM_ERROR"
    UCM_UNAVAILABLE = "UCM_UNAVAILABLE"
    UCM_INTEGRATION_FAILED = "UCM_INTEGRATION_FAILED"
    UCM_CAPABILITY_MISSING = "UCM_CAPABILITY_MISSING"

    # Tool errors
    TOOL_ERROR = "TOOL_ERROR"
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    ACTION_NOT_SUPPORTED = "ACTION_NOT_SUPPORTED"
    INTROSPECTION_ERROR = "INTROSPECTION_ERROR"
    PROCESSING_ERROR = "PROCESSING_ERROR"

    # Resource errors
    RESOURCE_ERROR = "RESOURCE_ERROR"
    RESOURCE_NOT_FOUND = "RESOURCE_NOT_FOUND"
    RESOURCE_CONFLICT = "RESOURCE_CONFLICT"
    RESOURCE_UNAVAILABLE = "RESOURCE_UNAVAILABLE"


# FastMCP-style structured error classes
class ToolError(Exception):
    """FastMCP-style tool error that provides structured, agent-friendly error messages.

    Error messages from ToolError are always sent to clients, regardless of
    mask_error_details setting, following FastMCP patterns.
    """

    def __init__(
        self,
        message: str,
        error_code: str = ErrorCodes.TOOL_ERROR,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        suggestions: Optional[List[str]] = None,
        examples: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ):
        """Initialize structured tool error.

        Args:
            message: Human-readable error message
            error_code: Machine-readable error code from ErrorCodes
            field: Field name that caused the error (if applicable)
            value: Invalid value that caused the error (if applicable)
            suggestions: List of actionable suggestions for fixing the error
            examples: Working examples to help resolve the error
            context: Additional context information
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.field = field
        self.value = value
        self.suggestions = suggestions or []
        self.examples = examples or {}
        self.context = context or {}
