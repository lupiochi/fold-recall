"""Test-session setup shared by every test file.

The MCP stdio client binds `errlog=sys.stderr` as a default argument, that is, the stderr of whoever imports it
first. If the first import happens inside a test that uses `capfd`, the client keeps that test's temporary stderr
file, which is closed when the test ends, and every later test that starts an MCP server subprocess fails with a
ValueError. Importing the client once here, at collection time, binds it to the session's stderr instead, so the
tests no longer depend on the order in which the files run.
"""

try:
    import mcp.client.stdio  # noqa: F401
except ImportError:  # the agent extra is not installed; the tests that need it skip
    pass
