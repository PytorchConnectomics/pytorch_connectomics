"""Tests for decode_abiss external wrapper."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

from connectomics.config import load_config, resolve_default_profiles
from connectomics.decoding import abiss_runner, decode_abiss
from connectomics.decoding.decoders.abiss import _resolve_python_script_path


def test_decode_abiss_with_list_command_writes_npy_output():
    pred = np.zeros((3, 6, 8, 10), dtype=np.float32)
    pred[0, 1:4, 2:6, 3:8] = 0.9

    command = [
        sys.executable,
        "-c",
        (
            "import h5py, numpy as np; "
            "x = h5py.File('{input_h5}', 'r')['{input_dataset}'][:]; "
            "y = (x[0] > 0.5).astype(np.uint64); "
            "np.save('{output_npy}', y)"
        ),
    ]

    seg = decode_abiss(pred, command=command)
    assert seg.shape == (6, 8, 10)
    assert np.issubdtype(seg.dtype, np.integer)
    assert seg.max() == 1
    assert seg[2, 3, 4] == 1


def test_decode_abiss_with_string_command_writes_h5_output():
    pred = np.zeros((3, 5, 7, 9), dtype=np.float32)
    pred[1, 1:4, 2:5, 3:7] = 1.0

    command = (
        f'{sys.executable} -c "'
        "import h5py, numpy as np; "
        "x = h5py.File('{input_h5}', 'r')['{input_dataset}'][:]; "
        "y = (x[1] > 0.5).astype(np.uint64); "
        "f = h5py.File('{output_h5}', 'w'); "
        "f.create_dataset('{output_dataset}', data=y); "
        'f.close()"'
    )

    seg = decode_abiss(pred, command=command)
    assert seg.shape == (5, 7, 9)
    assert seg.max() == 1
    assert seg[2, 3, 4] == 1


def test_decode_abiss_raises_if_output_missing():
    pred = np.zeros((3, 4, 4, 4), dtype=np.float32)

    command = [sys.executable, "-c", "print('no output written')"]

    with pytest.raises(FileNotFoundError, match="did not produce output file"):
        decode_abiss(pred, command=command)


def test_decode_abiss_requires_abiss_home_only_when_placeholder_used(monkeypatch, tmp_path):
    pred = np.zeros((3, 4, 4, 4), dtype=np.float32)
    monkeypatch.delenv("PYTC_ABISS_HOME", raising=False)

    # Missing abiss_home raises when {abiss_home} is in command.
    with pytest.raises(RuntimeError, match="abiss_home"):
        decode_abiss(pred, command=[sys.executable, "-c", "print('{abiss_home}')"])

    # Explicit abiss_home renders {abiss_home}.
    marker = tmp_path / "explicit_home"
    marker.mkdir()
    cmd = [
        sys.executable,
        "-c",
        (
            "import numpy as np; "
            f"assert '{{abiss_home}}' == {marker.resolve().as_posix()!r}; "
            "np.save('{output_npy}', np.ones((4, 4, 4), dtype=np.uint32))"
        ),
    ]
    seg = decode_abiss(pred, command=cmd, abiss_home=str(marker))
    assert seg.shape == (4, 4, 4) and seg.max() == 1

    # PYTC_ABISS_HOME env fallback renders {abiss_home}.
    monkeypatch.setenv("PYTC_ABISS_HOME", str(marker))
    seg_env = decode_abiss(pred, command=cmd)
    assert seg_env.shape == (4, 4, 4) and seg_env.max() == 1


def test_decode_abiss_conditional_abiss_home_arg_and_default_template(monkeypatch, tmp_path):
    import yaml

    from connectomics.decoding.decoders.abiss import _format_command

    templates_path = (
        Path(__file__).resolve().parents[2]
        / "connectomics/config/templates/decoding_templates.yaml"
    )
    templates = yaml.safe_load(templates_path.read_text(encoding="utf-8"))
    default_cmd = templates["decoding_templates"]["decoding_abiss"]["steps"][0]["kwargs"]["command"]
    assert "{abiss_home_arg}" in default_cmd

    mapping = {
        "python_exe": sys.executable,
        "input_h5": "/tmp/in.h5",
        "output_h5": "/tmp/out.h5",
    }
    # Omitted abiss_home renders no --abiss-home flag.
    rendered_none, use_shell = _format_command(default_cmd, mapping, abiss_home_path=None)
    assert use_shell and isinstance(rendered_none, str)
    assert "--abiss-home" not in rendered_none
    assert "  " not in rendered_none

    # Explicit / env abiss_home renders --abiss-home <path>.
    home = tmp_path / "abiss checkout"
    home.mkdir()
    rendered_set, _ = _format_command(default_cmd, mapping, abiss_home_path=home)
    assert isinstance(rendered_set, str)
    assert "--abiss-home" in rendered_set and home.as_posix() in rendered_set

    # End-to-end decode_abiss with {abiss_home_arg}: omitted, env, and explicit.
    pred = np.zeros((3, 4, 4, 4), dtype=np.float32)
    monkeypatch.delenv("PYTC_ABISS_HOME", raising=False)
    list_cmd = [
        sys.executable,
        "-c",
        (
            "import numpy as np, sys; "
            "np.save('{output_npy}', np.full((4, 4, 4), len(sys.argv[1:]), dtype=np.uint32))"
        ),
        "{abiss_home_arg}",
    ]
    assert decode_abiss(pred, command=list_cmd).max() == 0
    assert decode_abiss(pred, command=list_cmd, abiss_home=str(home)).max() == 2
    monkeypatch.setenv("PYTC_ABISS_HOME", str(home))
    assert decode_abiss(pred, command=list_cmd).max() == 2


def test_decode_abiss_with_relative_script_command_outside_repo_cwd(monkeypatch, tmp_path):
    installation = tmp_path / "installation"
    installation.mkdir()
    (installation / "decode.py").write_text(
        "import sys, numpy as np\n"
        "x = np.load(sys.argv[1])\n"
        "np.save(sys.argv[2], (x[0] > 0.5).astype(np.uint64))\n"
    )
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.chdir(launch)
    monkeypatch.setenv("PYTC_ABISS_HOME", str(installation))
    pred = np.ones((3, 6, 8, 10), dtype=np.float32)
    seg = decode_abiss(pred, command=[sys.executable, "decode.py", "{input_npy}", "{output_npy}"])
    assert seg.shape == (6, 8, 10)
    assert np.issubdtype(seg.dtype, np.integer)
    assert np.all(seg == 1)


def test_decode_abiss_explicit_home_overrides_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTC_ABISS_HOME", str(tmp_path / "missing"))
    command = [
        sys.executable,
        "-c",
        "import numpy as np; np.save('{output_npy}', np.ones((2, 2, 2), dtype=np.uint64))",
    ]
    seg = decode_abiss(np.ones((3, 2, 2, 2)), command=command, abiss_home=str(tmp_path))
    assert np.all(seg == 1)


@pytest.mark.parametrize("as_string", [False, True])
def test_python_module_command_is_not_rewritten(tmp_path, as_string):
    tokens = [sys.executable, "-m", "connectomics.decoding.abiss_runner", "--help"]
    command = shlex.join(tokens) if as_string else tokens
    assert _resolve_python_script_path(command, [tmp_path]) == command


@pytest.mark.parametrize("source", ["path", "env", "explicit"])
def test_default_template_invokes_packaged_abiss_runner(monkeypatch, tmp_path, source):
    templates = (
        Path(__file__).resolve().parents[2]
        / "connectomics/config/templates/decoding_templates.yaml"
    )
    config_path = tmp_path / "decode.yaml"
    config_path.write_text(
        f"_base_: {templates.as_posix()}\n"
        "default:\n"
        "  decoding:\n"
        "    steps:\n"
        "      - template: decoding_abiss\n"
    )
    cfg = resolve_default_profiles(load_config(config_path), mode="test")
    step = cfg.decoding.steps[0]
    assert step.name == "decode_abiss"
    installation = tmp_path / "abiss  {checkout}'s home"
    binary = installation / "build/ws"
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.delenv("PYTC_ABISS_HOME", raising=False)
    if source == "path":
        monkeypatch.setenv("PATH", str(binary.parent))
        binary.chmod(0o755)
    elif source == "env":
        monkeypatch.setenv("PYTC_ABISS_HOME", str(installation))
    else:
        monkeypatch.setenv("PYTC_ABISS_HOME", str(tmp_path / "other"))
    predictions = np.ones((3, 2, 3, 4), dtype=np.float32)
    expected = np.arange(24, dtype=np.uint64).reshape(2, 3, 4)
    commands = []

    def fake_ws(**kwargs):
        assert kwargs["ws_binary"] == binary
        np.testing.assert_array_equal(kwargs["predictions_czyx"][0], predictions)
        assert kwargs["ws_size_threshold"] == 800
        return expected

    def run_packaged_module(command, *, shell, env, cwd, check, timeout):
        assert shell and check
        tokens = shlex.split(command)
        assert tokens[:3] == [sys.executable, "-m", "connectomics.decoding.abiss_runner"]
        if source == "path":
            assert "--abiss-home" not in tokens
        else:
            assert tokens[3:5] == ["--abiss-home", str(installation)]
        commands.append(tokens)
        # Exercise the module's real argument parser and HDF5 IO, substituting
        # only the unavailable external watershed binary.
        monkeypatch.setattr(sys, "argv", [abiss_runner.__file__, *tokens[3:]])
        assert abiss_runner.main() == 0

    monkeypatch.setattr(abiss_runner, "_run_abiss_ws", fake_ws)
    monkeypatch.setattr("connectomics.decoding.decoders.abiss.subprocess.run", run_packaged_module)
    actual = decode_abiss(
        predictions, abiss_home=str(installation) if source == "explicit" else None, **step.kwargs
    )
    assert len(commands) == 1
    np.testing.assert_array_equal(actual, expected)


def test_single_batch_threshold_is_run_and_named_as_batch(tmp_path, monkeypatch):
    """One value in ``ws_merge_thresholds`` must use that value and write ``_mt0``."""
    binary = tmp_path / "build/ws"
    binary.parent.mkdir(parents=True)
    binary.touch()
    pred = tmp_path / "pred.h5"
    abiss_runner.write_hdf5(str(pred), np.ones((3, 2, 3, 4), dtype=np.float32), dataset="main")
    expected = np.arange(24, dtype=np.uint64).reshape(2, 3, 4)
    seen = {}

    def fake_ws(**kwargs):
        seen.update(kwargs)
        return expected

    monkeypatch.setattr(abiss_runner, "_run_abiss_ws", fake_ws)
    monkeypatch.setattr(
        sys,
        "argv",
        [abiss_runner.__file__, "--abiss-home", str(tmp_path), "--input", str(pred)]
        + ["--output", str(tmp_path / "seg.h5"), "--ws-merge-thresholds", "0.54"],
    )
    assert abiss_runner.main() == 0
    assert seen["ws_merge_threshold"] == 0.54 and "ws_merge_thresholds" not in seen
    np.testing.assert_array_equal(
        abiss_runner.read_hdf5(str(tmp_path / "seg_mt0.h5"), dataset="main"), expected
    )
