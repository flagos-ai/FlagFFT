from flagfft_codegen import _CODELET_DIR


def test_codelet_directory_lives_under_codegen():
    assert _CODELET_DIR.name == "codelet"
    assert (_CODELET_DIR / "utils.py").is_file()
    assert (_CODELET_DIR / "radix16.py").is_file()
