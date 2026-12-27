# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The steering API key reaches the Rust frontend's ``--args-json``.

The Rust ``frontend`` subcommand reads no environment on the Python-supervised
path, so ``VLLM_STEERING_API_KEY`` has to be resolved here. Without it the
mutating steering-module endpoints would be served unauthenticated.
"""

import pytest

from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.utils import _RUST_FRONTEND_ENV_ARGS, rust_frontend_args


def _args_json(monkeypatch, cli_args, env):
    for name in _RUST_FRONTEND_ENV_ARGS.values():
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )
    return rust_frontend_args(args, None)


def test_env_steering_api_key_is_forwarded(monkeypatch):
    args_json = _args_json(monkeypatch, [], {"VLLM_STEERING_API_KEY": "env-key"})
    assert args_json["steering_api_key"] == "env-key"


def test_cli_steering_api_key_wins_over_env(monkeypatch):
    args_json = _args_json(
        monkeypatch,
        ["--steering-api-key", "cli-key"],
        {"VLLM_STEERING_API_KEY": "env-key"},
    )
    assert args_json["steering_api_key"] == ["cli-key"]


@pytest.mark.parametrize("env", [{}, {"VLLM_STEERING_API_KEY": ""}])
def test_unset_steering_api_key_is_left_out(monkeypatch, env):
    assert "steering_api_key" not in _args_json(monkeypatch, [], env)
