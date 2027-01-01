"""On Windows, the course switches off the processor commands that stopped PyTorch."""

import os
import subprocess
import sys

CODE = "import sys; sys.platform = 'win32'; import flowworld, os; print(os.environ[{!r}])"
NAME = "ONEDNN_MAX_CPU_ISA"


def limit(**more):
    env = {key: value for key, value in os.environ.items() if key != NAME} | more
    command = [sys.executable, "-c", CODE.format(NAME)]
    return subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout


def test_windows_works_without_amx_but_your_own_setting_wins():
    assert limit().strip() == "AVX512_CORE_BF16"
    assert limit(**{NAME: "AVX2"}).strip() == "AVX2"
