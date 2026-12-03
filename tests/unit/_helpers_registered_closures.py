"""Build the production registry and reach the closures its ``_register_*`` methods publish."""

from unittest.mock import MagicMock, patch

from src.revenium_mcp_server.common.tool_surface import public_tool_for
from src.revenium_mcp_server.tool_configuration.config import ToolConfig
from src.revenium_mcp_server.tool_configuration.registry import ToolConfigurationRegistry


def make_registry(
    profile: str = "starter",
    custom_overrides: dict | None = None,
    tool_enabled: dict | None = None,
) -> ToolConfigurationRegistry:
    """Create a registry backed by a testing-safe ToolConfig."""
    tc = ToolConfig.create_for_testing(
        profile=profile,
        custom_overrides=custom_overrides or {},
        tool_enabled=tool_enabled or {},
    )
    return ToolConfigurationRegistry(tool_config=tc)


async def get_registered_closure(registry, method_name: str) -> object:
    """Call a _register_* method and return the closure both of its published tools run."""
    mcp = MagicMock()
    register_method = getattr(registry, method_name)
    with patch.object(registry.tool_config, "is_tool_enabled", return_value=True):
        await register_method(mcp)
    return mcp.tool.call_args_list[0][0][0].__wrapped__


async def call_through_the_boundary(
    register_method_name, tool_name, arguments, *, execute=False
):
    """Call a registered tool the way an MCP client does and capture what reaches it.

    The real FastMCP binding and FrameworkLeakGuardMiddleware run, so an
    undeclared name comes back as the customer-facing refusal. With
    ``execute`` the real handler answers instead of the capturing stand-in.
    """
    from fastmcp import Client, FastMCP
    from mcp.types import TextContent

    from src.revenium_mcp_server.middleware.framework_leak_guard import (
        FrameworkLeakGuardMiddleware,
    )

    tool_name = public_tool_for(tool_name, arguments.get("action", "get_capabilities"))
    mcp = FastMCP(f"{tool_name}-boundary")
    mcp.add_middleware(FrameworkLeakGuardMiddleware())
    await getattr(make_registry(profile="business"), register_method_name)(mcp)
    captured: dict = {}

    async def fake_execution(tool_name, action, arguments, tool_class):
        captured.update(arguments)
        return [TextContent(type="text", text="ok")]

    if execute:
        async with Client(mcp) as client:
            result = await client.call_tool(tool_name, arguments, raise_on_error=False)
    else:
        with patch(
            "src.revenium_mcp_server.common.tool_execution.standardized_tool_execution",
            new=fake_execution,
        ):
            async with Client(mcp) as client:
                result = await client.call_tool(
                    tool_name, arguments, raise_on_error=False
                )
    text = "\n".join(getattr(part, "text", "") for part in result.content)
    return result.is_error, text, captured
