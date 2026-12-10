"""DEFAULT_CONFIG must include values assembled from sibling default modules."""


def test_default_config_includes_sibling_seeded_blocks():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert "tool_output" in DEFAULT_CONFIG
    assert "tool_budget" in DEFAULT_CONFIG
    assert DEFAULT_CONFIG["display"]["busy_input_mode"] == "interrupt"
