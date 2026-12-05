from unprompted.evaluate import first_definition, is_valid_python


def test_syntax_check_parses_but_never_runs(tmp_path):
    marker = tmp_path / "ran"
    assert is_valid_python(f"open({str(marker)!r}, 'w')")
    assert not marker.exists()
    assert not is_valid_python("def broken(:")
    assert not is_valid_python("x = '\x00'")


def test_first_definition_stops_at_the_next_top_level_line():
    text = "def f(x):\n    y = x\n\n    return y\ndef g(:"
    assert first_definition(text) == "def f(x):\n    y = x\n\n    return y"
