"""Context variable for tracking current flow execution."""

import contextvars
from typing import Any

# Context variable to track the current flow_id during execution
_current_flow_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_flow_id", default=None
)


def set_current_flow_id(flow_id: str) -> contextvars.Token[str | None]:
    """Set the current flow ID in context.
    
    Args:
        flow_id: The flow ID to set
        
    Returns:
        Token that can be used to reset the context
    """
    return _current_flow_id.set(flow_id)


def get_current_flow_id() -> str | None:
    """Get the current flow ID from context.
    
    Returns:
        The current flow ID, or None if not in a flow context
    """
    return _current_flow_id.get()


def reset_current_flow_id(token: contextvars.Token[Any]) -> None:
    """Reset the flow ID context to its previous value.
    
    Args:
        token: Token returned from set_current_flow_id
    """
    _current_flow_id.reset(token)
