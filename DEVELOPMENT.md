# Development Guide

This guide provides detailed information for developers working on the Revenium MCP Server.

## Prerequisites

- Python 3.11 or higher
- Virtual environment tool (venv, virtualenv, or conda)
- MCP-compatible client for testing (Claude Desktop, Claude Code, etc.)
- Git for version control

## Development Setup

### 1. Clone and Setup Environment

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/revenium-mcp.git
cd revenium-mcp

# Create and activate virtual environment
python3 -m venv venv  # On Windows: py -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install package in editable mode with development dependencies
pip install -e ".[dev]"
```

### 2. Environment Configuration

Create a `.env` file in the project root:

```bash
# Create .env file for development
cat > .env << EOF
# Required
REVENIUM_API_KEY=your_revenium_api_key
REVENIUM_TEAM_ID=your_team_id

# Optional - tool profile (starter or business)
TOOL_PROFILE=starter

# Optional - for AI routing feature
# OPENAI_API_KEY=your_openai_api_key
# AI_ROUTING_ENABLED=true

# Optional - debug logging
# LOG_LEVEL=DEBUG
EOF
```

**Important Notes:**
- Never use `export` commands - they're session-specific and will be lost when you close the terminal
- The server automatically loads `.env` when running from the virtual environment
- Default API endpoint is `https://api.revenium.ai` (no need to set REVENIUM_BASE_URL unless using a different endpoint)
- See `.env.example` for all available configuration options

## Testing

### Manual Testing with MCP Clients

**Claude Code:**
```bash
# Add to MCP settings
claude mcp add revenium-dev \
  -e REVENIUM_API_KEY=your_key \
  -e REVENIUM_TEAM_ID=your_team \
  -e REVENIUM_BASE_URL=https://api.revenium.ai \
  -- /path/to/revenium-mcp/venv/bin/python -m revenium_mcp_server
```

**Direct Execution:**
```bash
# Start server manually
python -m revenium_mcp_server
```

**Expected Output:**
```
Revenium MCP Server v<current version> ready with 7 tools
FastMCP <pinned fastmcp version>
Server name: Revenium MCP Server v<current version>
Transport: STDIO
```

The tool count reflects the active `TOOL_PROFILE`: the default `starter` profile registers 7 tools; `business` registers 20. The version string comes from `pyproject.toml`.

**Known Startup Warnings (can be ignored):**
- `DeprecationWarning: 'asyncio.iscoroutinefunction' is deprecated` - known and safe to ignore
- `WARNING: Auto-discovery failed: API key lacks required permissions` - Normal for dev environment

### Unit Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/revenium_mcp_server --cov-report=html

# Run specific test file
pytest tests/unit/test_auth.py

# Run with verbose output
pytest -v

# Run the unit suite across all cores (what CI does; needs the dev extra's pytest-xdist)
pytest tests/unit -n logical --dist worksteal

# Run specific test
pytest tests/unit/test_auth.py::TestAuthConfig
```

#### Tests are network-free by default

A test run cannot reach the network or use your real credentials, even when
your shell exports them:

- `tests/conftest.py` removes every `REVENIUM_*` variable from the environment
  and sets the fake values in `TEST_ENVIRONMENT` instead. The base URLs point
  at `.invalid` hosts, so config auto-discovery has nothing real to call.
  It also points the saved-configuration cache (`.revenium_cache`) at an
  empty path, so values you saved locally do not reach the tests.
- `pytest-socket` (in the `dev` and `test` extras) only lets sockets connect to
  loopback (`127.0.0.1`, `::1`, `localhost`) and Unix sockets. Any other
  connection raises `SocketConnectBlockedError`. Local stub servers, such as
  `pytest-httpserver` or the uvicorn servers the e2e tests start, keep working.

If pytest fails with `unrecognized arguments: --disable-socket`, your venv
predates this setup: run `pip install -e ".[dev]"` again.

#### Live integration runs (opt-in)

The live smoke and contract tests in `tests/integration/` call a real
environment. Set `REVENIUM_INTEGRATION_TESTS=1` (`true`, `yes` and `on` also
work; `0`, `false` or any other value keeps the isolation) to run them. The flag is read
before the override above: your `REVENIUM_*` variables pass through unchanged
(an unset `REVENIUM_API_KEY`, `REVENIUM_TEAM_ID` or `REVENIUM_BASE_URL` falls
back to the fake test value) and sockets are unrestricted for the whole run,
unit tests included. Point live runs at dev only:

```bash
REVENIUM_INTEGRATION_TESTS=1 \
REVENIUM_BASE_URL=https://api.dev.hcapp.io \
REVENIUM_API_KEY=<dev key> REVENIUM_TEAM_ID=<dev team> \
pytest tests/integration/test_live_analytics_smoke.py
```

### Testing AI Routing (Optional Feature)

```bash
# Add to your .env file:
cat >> .env << EOF
AI_ROUTING_ENABLED=true
OPENAI_API_KEY=sk-...
EOF

# Run server and verify self-metering
python -m revenium_mcp_server

# Check that OpenAI usage appears in Revenium dashboard
```

## Code Quality Standards

### Python Style Guidelines

- **PEP 8 Compliance**: Follow Python Enhancement Proposal 8
- **Type Annotations**: Use type hints for all function signatures
- **Docstrings**: Document all public functions, classes, and modules
- **Line Length**: Maximum 100 characters (soft limit)
- **Function Length**: Keep functions under 50 lines when possible
- **Cyclomatic Complexity**: Maximum complexity of 10

### Code Formatting

Linting and style are enforced with `ruff` (configured in `pyproject.toml` under `[tool.ruff]`):

```bash
# Check style/lint (the command CI runs)
ruff check src/ tests/
```

**For existing code:** large mechanical style changes should be separate PRs — focus on the files you are modifying.

### Linting

```bash
# Style/lint
ruff check src/ tests/

# Mypy regression gate (the type-check command CI runs)
uv run --extra dev python scripts/check_mypy_regressions.py

# Syntax smoke check (catches malformed merges; not a type gate)
python -m compileall -q src
```

#### Mypy posture

The repo's `[tool.mypy]` config is strict (`disallow_untyped_defs`,
`warn_return_any`, etc.) but the codebase carries a large pre-existing type
error backlog. Running raw `mypy src/` is therefore **expected to fail** on
current `main` until the BACK-1271 cleanup epic is complete.

The short-term gate is `scripts/check_mypy_regressions.py`. It diffs the
current mypy output against `scripts/mypy-baseline.txt` and only fails when
new errors are introduced — existing backlog errors do not block merges.

To regenerate the baseline after intentional improvements:

```bash
uv run --extra dev python scripts/check_mypy_regressions.py --update
```

`compileall` is a syntax-only smoke check (catches malformed merge conflict
resolution and similar) and does **not** validate types.

## Architecture Guidelines

### MCP Server Structure

```
src/revenium_mcp_server/
├── __init__.py
├── enhanced_server.py     # Main MCP server entry point
├── auth/                  # Authentication (api_key and clerk modes, tenant context)
├── client.py              # Revenium API client
├── constants.py           # Centralized constants
├── core/                  # Shared infrastructure (caching, helpers)
├── tools_decomposed/      # Individual MCP tools
├── capability_manager/    # Tool capability discovery
└── ai_routing/            # Optional AI query routing
```

### Key Principles

1. **Centralized Configuration**: All constants in `constants.py`
2. **API Version Consistency**: Use API v2 endpoints consistently
3. **Error Handling**: Use structured error responses
4. **Logging**: Log to stderr (not stdout) for stdio transport
5. **Type Safety**: Full type annotations for maintainability

### Configuration Constants (`constants.py`)

The `constants.py` module serves as the single source of truth for all configuration constants used throughout the MCP server. This centralized approach prevents duplication and ensures consistency.

**Available Constants:**

```python
# API Configuration
DEFAULT_BASE_URL = "https://api.revenium.ai"  # Base URL without /meter or /profitstream paths
API_SUPPORTED_VERSIONS = ["v2"]               # Current API version - all endpoints use v2
AUTHENTICATION_METHODS = ["api_key"]          # Supported authentication methods

# Rate Limiting
API_RATE_LIMIT_PER_MINUTE = 1000  # Requests per minute limit
API_BURST_LIMIT = 100              # Burst request limit

# Profile Configuration
DEFAULT_PROFILE = "starter"        # Default tool profile if not specified
MCP_SERVER_VERSION = get_package_version()  # MCP server version - dynamically retrieved
```

**Usage Guidelines:**

1. **Import constants instead of hardcoding values:**
   ```python
   # Good
   from revenium_mcp_server.constants import DEFAULT_BASE_URL, API_SUPPORTED_VERSIONS

   # Bad
   base_url = "https://api.revenium.ai"  # Don't hardcode
   ```

2. **When to use constants vs environment variables:**
   - Use **constants** for: Default values, API versions, rate limits, system-wide settings
   - Use **environment variables** for: User-specific configuration (API keys, team IDs, custom URLs)

3. **Modifying constants:**
   - Only modify constants when changing system-wide defaults
   - Document the reason for changes in commit messages
   - Update all dependent code and tests
   - Never override constants at runtime - use environment variables instead

4. **Rate limiting constants:**
   - `API_RATE_LIMIT_PER_MINUTE` and `API_BURST_LIMIT` are used by the capability discovery system
   - These values are reported to MCP clients in system capabilities
   - Modify only if Revenium API rate limits change

5. **Version management:**
   - `MCP_SERVER_VERSION` is dynamically retrieved from package metadata
   - It automatically reflects the version in `pyproject.toml`
   - Used in system capabilities and startup messages
   - Never hardcode version numbers elsewhere

**Example Usage:**

```python
from revenium_mcp_server.constants import (
    DEFAULT_BASE_URL,
    API_SUPPORTED_VERSIONS,
    API_RATE_LIMIT_PER_MINUTE,
    MCP_SERVER_VERSION
)

# Use in API client initialization
client = ReveniumClient(
    base_url=os.getenv("REVENIUM_BASE_URL", DEFAULT_BASE_URL),
    api_version=API_SUPPORTED_VERSIONS[0]
)

# Use in capability reporting
capabilities = {
    "server_version": MCP_SERVER_VERSION,
    "rate_limits": {
        "requests_per_minute": API_RATE_LIMIT_PER_MINUTE
    }
}
```

### Adding New MCP Tools

```python
# Example tool in tools_decomposed/
from mcp.types import TextContent

async def new_tool_handler(action: str, **kwargs) -> list[TextContent]:
    """Handle new tool operations.

    Args:
        action: The action to perform
        **kwargs: Additional parameters

    Returns:
        List of TextContent responses
    """
    # Implementation
    pass
```

## Commit Guidelines

### Commit Message Format

```
type(scope): brief description

Detailed explanation of what changed and why.

BREAKING CHANGE: description of breaking change (if applicable)

Fixes #issue_number
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions or updates
- `refactor`: Code refactoring
- `chore`: Maintenance tasks
- `perf`: Performance improvements

**Examples:**
```bash
git commit -m "feat(tools): add transaction lookup pagination support"
git commit -m "fix(auth): handle missing API key gracefully"
git commit -m "docs(README): clarify AI routing optional feature"
```

## Pull Request Process

### Before Submitting

1. **Create Feature Branch**
   ```bash
   git checkout -b feature/descriptive-name
   ```

2. **Make Changes**
   - Follow code quality guidelines
   - Add tests for new functionality
   - Update documentation

3. **Run Quality Checks**
   ```bash
   # Style/lint
   ruff check src/ tests/

   # Mypy regression gate (raw `mypy src/` is expected to fail until the
   # BACK-1271 cleanup epic completes — use the gate to confirm your change
   # does not introduce new type errors)
   uv run --extra dev python scripts/check_mypy_regressions.py

   # Run tests
   pytest
   ```

4. **Commit Changes**
   ```bash
   git add .
   git commit -m "type(scope): description"
   ```

5. **Push to Fork**
   ```bash
   git push origin feature/descriptive-name
   ```

### Pull Request Description Template

```markdown
## Description
Brief description of changes

## Motivation
Why these changes are needed

## Changes
- List of specific changes
- Each on its own line

## Testing
How these changes were tested

## Checklist
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] ruff check passes
- [ ] No breaking changes (or documented)
```

## Debugging

### Enable Debug Logging

```bash
# Add to .env file
echo "LOG_LEVEL=DEBUG" >> .env

# Run server
python -m revenium_mcp_server
```

### Common Issues

**Issue: ModuleNotFoundError**
```bash
# Reinstall in editable mode
pip install -e .
```

**Issue: API Authentication Fails**
```bash
# Verify .env file exists and has API key
cat .env | grep REVENIUM_API_KEY

# Test API connection
curl -H "x-api-key: YOUR_KEY_FROM_ENV" https://api.revenium.ai/profitstream/v2/api/sources/ai/anomaly
```

**Issue: MCP Client Can't Connect**
- Check server logs for stderr output
- Verify Python path in MCP client config
- Ensure virtual environment is activated
- Check that .env file is in project root

**Issue: Server shows deprecation warnings**
- Known issue - warnings can be safely ignored and do not affect functionality

## MCP Specification Compliance

This server implements [MCP Specification 2025-06-18](https://modelcontextprotocol.io/specification/2025-06-18).

### Key Requirements

- **Framework**: FastMCP (pinned exactly in `pyproject.toml` — see the inline comment there for why)
- **Transports**: stdio (default) and streamable HTTP (`TRANSPORT_MODE=http`, used by the Docker image)
- **Protocol**: JSON-RPC 2.0
- **Logging**: All logs to stderr (stdout reserved for JSON-RPC)

### Validation

```bash
# Verify FastMCP version
pip show fastmcp

# List installed tools in your MCP client
# (Server runs via stdio transport - no standalone CLI flags)
```

## API Endpoints

- **Base URL**: `https://api.revenium.ai` (the default — override with `REVENIUM_BASE_URL` only if Revenium support directs you to a different endpoint)

### Testing Endpoints

```bash
# Test anomaly endpoint
curl -H "x-api-key: YOUR_KEY" \
  https://api.revenium.ai/profitstream/v2/api/sources/ai/anomaly

# Test products endpoint
curl -H "x-api-key: YOUR_KEY" \
  https://api.revenium.ai/profitstream/v2/api/products
```

## Release Process

### Version Bumping

1. Update version in `pyproject.toml`
2. Run `uv lock` so the lockfile records the new version (the Docker build's `uv sync --locked` fails otherwise)
3. Set the same version in `server.json` (top-level `version` and every `packages[].version`); `tests/unit/test_mcp_registry_manifest.py` fails when they differ from `pyproject.toml`
4. Update `CHANGELOG.md` with changes (the runtime version is read dynamically from package metadata — never edit it in code)
5. Create release commit:
   ```bash
   git commit -m "chore: bump version to X.Y.Z"
   ```

### Publishing to PyPI

Releases are published by `.github/workflows/publish.yml` in the public repository, `revenium/revenium-mcp`. Do not upload from a laptop.

1. Merge the release into the public repository's `main`.
2. Tag that commit `vX.Y.Z`, the version in `pyproject.toml`, and push the tag. The workflow runs no tests of its own, so the release has to be tested before this step.

Any push of a `v*` tag to the public repository starts the release. That includes the tag push at the end of `export_public_repo_step_2.sh`, which follows its push to `main` with no pause.

The workflow builds the wheel and the source archive, scans them and `uv.lock` for malware, uploads them to PyPI with trusted publishing (no stored token), and creates a GitHub Release with the scan report attached. A malware hit or a scan that cannot complete stops it before the upload.

To rehearse, run the workflow by hand from the Actions tab: a manual run builds and scans but never uploads, and so does a pull request that changes the workflow. With `inject_eicar` checked on a manual run, the EICAR anti-virus test file is added to the build and the scan must fail.

The release depends on three settings held outside this repository. A rehearsal passes without them, because it never reaches the upload:

- On pypi.org, project `revenium-mcp`, under Publishing: a GitHub publisher with owner `revenium`, repository `revenium-mcp`, workflow `publish.yml` and environment `pypi`. Renaming the workflow file or the environment breaks the upload until this entry changes too.
- On the public repository, the `pypi` environment, with deployments limited to tags `v*`. It has no required reviewers, so a pushed `v*` tag publishes without a manual approval. GitHub creates a missing environment by itself, with no protection, so check that it exists.
- On the public repository, a tag ruleset that limits who can create, move or delete `v*`. A tag push runs the workflow file of the tagged commit, so this ruleset is what stops a release that skips the scan; the checks inside the workflow guard against mistakes only.

## Additional Resources

- [MCP Specification](https://modelcontextprotocol.io/specification/2025-06-18)
- [FastMCP Documentation](https://pypi.org/project/fastmcp/)
- [Revenium API Documentation](https://docs.revenium.io)
- [Python Packaging Guide](https://packaging.python.org/)

## Getting Help

- **Issues**: [GitHub Issues](https://github.com/revenium/revenium-mcp/issues)
- **Questions**: support@revenium.io
- **Security**: Follow [Security Policy](./SECURITY.md)
