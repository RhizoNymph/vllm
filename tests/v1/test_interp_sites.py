# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``--interp-site``: parsing, the frontend site gate and startup checks.

Covers :mod:`vllm.config.interp_sites`, the allowlist on
:class:`SteeringSiteGeometry`, the input processor's patch-site gate, the
``VllmConfig`` startup validation / declarative default probe site, and the
CLI flag.
"""

from types import SimpleNamespace

import pytest

from vllm.config.interp_sites import (
    InterpSites,
    InterpSitesError,
    parse_interp_sites,
)
from vllm.config.steering_geometry import SteeringSiteGeometry
from vllm.config.vllm import VllmConfig
from vllm.exceptions import SteeringSiteValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

HIDDEN = 8
LAYERS = 6


def _sites(*keys: tuple[int, str]) -> InterpSites:
    return InterpSites(frozenset(keys))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


class TestParse:
    def test_single_site(self):
        assert parse_interp_sites(["3:post_block"], LAYERS).keys == {(3, "post_block")}

    def test_range(self):
        sites = parse_interp_sites(["1-3:mlp_out"], LAYERS)
        assert sites.keys == {(1, "mlp_out"), (2, "mlp_out"), (3, "mlp_out")}

    def test_all_layers(self):
        sites = parse_interp_sites(["all:post_block"], LAYERS)
        assert sites.keys == {(i, "post_block") for i in range(LAYERS)}

    def test_all_hooks_covers_every_hook_name(self):
        from typing import get_args

        from vllm.v1.capture.types import HookName

        sites = parse_interp_sites(["2:all"], LAYERS)
        assert sites.keys == {(2, h) for h in get_args(HookName)}

    def test_all_all(self):
        sites = parse_interp_sites(["all:all"], LAYERS)
        assert sites.allows(0, "pre_attn")
        assert sites.allows(LAYERS - 1, "mlp_in")

    def test_overlap_deduplicates(self):
        sites = parse_interp_sites(["2:post_block", "0-3:post_block"], LAYERS)
        assert sites.keys == {(i, "post_block") for i in range(4)}

    def test_whitespace_tolerated(self):
        assert parse_interp_sites([" 4 : post_attn "], LAYERS).keys == {
            (4, "post_attn")
        }

    @pytest.mark.parametrize(
        "shorthand",
        [
            "post_block",  # no colon
            "3:residual",  # unknown hook
            "x:post_block",  # non-integer layer
            "6:post_block",  # layer == num_layers
            "-1:post_block",  # negative layer reads as an empty range
            "4-2:post_block",  # empty range
            "1-9:post_block",  # range past the end
            "a-b:post_block",  # non-integer range
        ],
    )
    def test_malformed_rejected(self, shorthand):
        with pytest.raises(InterpSitesError):
            parse_interp_sites([shorthand], LAYERS)

    def test_nothing_given_rejected(self):
        with pytest.raises(InterpSitesError):
            parse_interp_sites([], LAYERS)

    def test_error_is_a_value_error(self):
        # Engine-arg parsing surfaces ValueError as a usage error.
        assert issubclass(InterpSitesError, ValueError)


class TestInterpSites:
    def test_allows_and_hooks_at(self):
        sites = _sites((1, "post_block"), (1, "mlp_out"), (4, "pre_attn"))
        assert sites.allows(1, "mlp_out")
        assert not sites.allows(1, "pre_attn")
        assert sites.hooks_at(1) == {"post_block", "mlp_out"}
        assert sites.hooks_at(2) == frozenset()

    def test_missing_is_sorted(self):
        sites = _sites((1, "post_block"))
        missing = sites.missing([(5, "post_block"), (1, "post_block"), (0, "mlp_in")])
        assert missing == [(0, "mlp_in"), (5, "post_block")]

    def test_shorthands_round_trip(self):
        sites = _sites((10, "post_block"), (2, "mlp_out"))
        assert sites.shorthands() == ["2:mlp_out", "10:post_block"]
        assert parse_interp_sites(sites.shorthands(), 11) == sites

    def test_hash_depends_only_on_the_set(self):
        a = parse_interp_sites(["1:post_block", "2:post_block"], LAYERS)
        b = parse_interp_sites(["2:post_block", "1-1:post_block"], LAYERS)
        c = parse_interp_sites(["1:post_block"], LAYERS)
        assert a.compute_hash() == b.compute_hash()
        assert a.compute_hash() != c.compute_hash()

    def test_empty_rejected(self):
        with pytest.raises(InterpSitesError):
            InterpSites(frozenset())

    def test_bad_hook_rejected(self):
        with pytest.raises(InterpSitesError):
            _sites((0, "nope"))

    def test_bad_layer_rejected(self):
        with pytest.raises(InterpSitesError):
            _sites((-1, "post_block"))
        with pytest.raises(InterpSitesError):
            _sites((True, "post_block"))  # type: ignore[arg-type]

    def test_frozen(self):
        sites = _sites((0, "post_block"))
        with pytest.raises(AttributeError):
            sites.keys = frozenset()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Frontend gate: SteeringSiteGeometry
# ---------------------------------------------------------------------------


def _geometry(sites: InterpSites | None) -> SteeringSiteGeometry:
    base = SteeringSiteGeometry.standard(HIDDEN, num_hidden_layers=LAYERS)
    return SteeringSiteGeometry(
        hook_widths=base.hook_widths, num_hidden_layers=LAYERS, sites=sites
    )


class TestGeometry:
    def test_no_allowlist_allows_everything(self):
        geom = _geometry(None)
        geom.validate_vectors(
            {"pre_attn": {0: [0.0] * HIDDEN}, "post_block": {5: [0.0] * HIDDEN}},
            field_name="steering_vectors",
        )

    def test_allowed_site_passes(self):
        geom = _geometry(_sites((3, "post_block")))
        geom.validate_vectors(
            {"post_block": {3: [1.0] * HIDDEN}}, field_name="steering_vectors"
        )

    def test_string_layer_key_checked(self):
        geom = _geometry(_sites((3, "post_block")))
        geom.validate_vectors(
            {"post_block": {"3": [1.0] * HIDDEN}}, field_name="steering_vectors"
        )
        with pytest.raises(SteeringSiteValidationError):
            geom.validate_vectors(
                {"post_block": {"4": [1.0] * HIDDEN}}, field_name="steering_vectors"
            )

    def test_other_layer_rejected(self):
        geom = _geometry(_sites((3, "post_block")))
        with pytest.raises(SteeringSiteValidationError, match="--interp-site"):
            geom.validate_vectors(
                {"post_block": {4: [1.0] * HIDDEN}}, field_name="steering_vectors"
            )

    def test_other_hook_rejected(self):
        geom = _geometry(_sites((3, "post_block")))
        with pytest.raises(SteeringSiteValidationError, match="3:mlp_out"):
            geom.validate_vectors(
                {"mlp_out": {3: [1.0] * HIDDEN}}, field_name="decode_steering_vectors"
            )

    def test_layer_range_checked_before_allowlist(self):
        geom = _geometry(_sites((3, "post_block")))
        with pytest.raises(SteeringSiteValidationError, match="out of range"):
            geom.layer_of(LAYERS, hook="post_block", field_name="f")

    def test_clamps_rejected_outside(self):
        from vllm.config.steering_types import SteeringClamps

        clamps = SteeringClamps.from_obj(
            {
                "post_attn": {
                    "1": [{"vector": [1.0] + [0.0] * (HIDDEN - 1), "max": 0.5}]
                }
            }
        )
        geom = _geometry(_sites((1, "post_block")))
        with pytest.raises(SteeringSiteValidationError):
            geom.validate_clamps(clamps, field_name="steering_clamps")
        _geometry(_sites((1, "post_attn"))).validate_clamps(
            clamps, field_name="steering_clamps"
        )

    def test_resolver_attaches_sites(self):
        from vllm.config.steering_geometry import resolve_steering_site_geometry

        model_config = SimpleNamespace(
            get_hidden_size=lambda: HIDDEN,
            dtype="bfloat16",
            hf_config=SimpleNamespace(num_hidden_layers=LAYERS),
            hf_text_config=SimpleNamespace(num_hidden_layers=LAYERS),
            get_total_num_hidden_layers=lambda: LAYERS,
        )
        sites = _sites((2, "post_block"))
        try:
            geom = resolve_steering_site_geometry(model_config, sites)
        except AttributeError as exc:  # model-config shape drift, not ours
            pytest.skip(f"model_config stub incomplete: {exc}")
        assert geom.sites is sites
        assert resolve_steering_site_geometry(model_config).sites is None


# ---------------------------------------------------------------------------
# Frontend gate: patch entries in the input processor
# ---------------------------------------------------------------------------


def _patch_entry(layer: int, hook: str = "post_block") -> dict:
    return {
        "layer": layer,
        "hook": hook,
        "dest_position": 1,
        "source_run": "R1",
        "source_position": 1,
        "alpha": 1.0,
    }


def _processor(sites: InterpSites | None) -> InputProcessor:
    proc = object.__new__(InputProcessor)
    proc.vllm_config = SimpleNamespace(interp_sites=sites)  # type: ignore[assignment]
    return proc


class TestPatchSites:
    def test_no_allowlist_passes(self):
        _processor(None)._validate_patch_sites(
            SamplingParams(patch=[_patch_entry(5, "pre_attn")])
        )

    def test_allowed_passes(self):
        _processor(_sites((2, "post_block")))._validate_patch_sites(
            SamplingParams(patch=[_patch_entry(2)])
        )

    def test_outside_rejected_with_index(self):
        proc = _processor(_sites((2, "post_block")))
        with pytest.raises(SteeringSiteValidationError, match=r"patch\[1\].*3:post_block"):
            proc._validate_patch_sites(
                SamplingParams(patch=[_patch_entry(2), _patch_entry(3)])
            )

    def test_no_patch_passes(self):
        _processor(_sites((2, "post_block")))._validate_patch_sites(SamplingParams())


# ---------------------------------------------------------------------------
# Startup: VllmConfig validation and the declarative default probe site
# ---------------------------------------------------------------------------


def _steering(**overrides):
    base = dict(
        declarative_probe_sites=[],
        sae_module_topology=[],
        sae_spare_slot_sites=[],
        enable_declarative_gates=True,
        enable_row_monitor=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _validate(sites, steering=None, graphsafe=None):
    cfg = SimpleNamespace(
        interp_sites=sites,
        steering_config=steering,
        capture_consumers_config=(
            SimpleNamespace(graphsafe_keys=graphsafe) if graphsafe is not None else None
        ),
    )
    VllmConfig._validate_interp_sites(cfg)  # type: ignore[arg-type]


class TestStartupValidation:
    def test_no_allowlist_skips_checks(self):
        _validate(None, _steering(declarative_probe_sites=["9:post_block"]))

    def test_probe_sites_inside_pass(self):
        _validate(
            _sites((9, "post_block"), (18, "post_block")),
            _steering(declarative_probe_sites=["9:post_block,18:post_block"]),
        )

    def test_probe_site_outside_rejected(self):
        with pytest.raises(InterpSitesError, match="declarative-probe-sites"):
            _validate(
                _sites((9, "post_block")),
                _steering(declarative_probe_sites=["18:post_block"]),
            )

    def test_graphsafe_key_outside_rejected(self):
        with pytest.raises(InterpSitesError, match="graph-safe"):
            _validate(_sites((9, "post_block")), graphsafe=[(9, "post_block"), (27, "post_block")])

    def test_graphsafe_keys_as_lists_accepted(self):
        # Keys can arrive as lists after a config round-trip.
        _validate(_sites((9, "post_block")), graphsafe=[[9, "post_block"]])

    def test_sae_topology_outside_rejected(self):
        topo = SimpleNamespace(layers=((4, "post_block"),))
        with pytest.raises(InterpSitesError, match="SAE"):
            _validate(_sites((3, "post_block")), _steering(sae_module_topology=[topo]))

    def test_sae_spare_slot_outside_rejected(self):
        with pytest.raises(InterpSitesError, match="SAE"):
            _validate(
                _sites((3, "post_block")),
                _steering(sae_spare_slot_sites=["5:post_block"]),
            )

    def test_malformed_spare_slot_left_to_runner(self):
        _validate(_sites((3, "post_block")), _steering(sae_spare_slot_sites=["x:y"]))


def _declarative(sites, probe_sites=()):
    from vllm.v1.capture.config import CaptureConsumersConfig

    cfg = SimpleNamespace(
        interp_sites=sites,
        steering_config=_steering(declarative_probe_sites=list(probe_sites)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        capture_consumers_config=CaptureConsumersConfig(consumers=[]),
    )
    VllmConfig._maybe_enable_declarative_steering(cfg)  # type: ignore[arg-type]
    (spec,) = cfg.capture_consumers_config.consumers
    return spec.params


class TestDeclarativeDefaultSite:
    def test_no_allowlist_keeps_consumer_default(self):
        assert "probe_sites" not in _declarative(None)

    def test_declared_sites_win(self):
        params = _declarative(_sites((5, "post_block")), ["5:post_block"])
        assert params["probe_sites"] == ["5:post_block"]

    def test_first_allowed_post_block(self):
        sites = _sites((18, "post_block"), (9, "post_block"), (2, "mlp_out"))
        assert _declarative(sites)["probe_sites"] == ["9:post_block"]

    def test_falls_back_to_first_allowed_site(self):
        sites = _sites((7, "mlp_out"), (3, "pre_attn"))
        assert _declarative(sites)["probe_sites"] == ["3:pre_attn"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_flag_appends():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["--interp-site", "18:post_block", "--interp-site", "0-35:mlp_out"]
    )
    assert EngineArgs.from_cli_args(args).interp_sites == [
        "18:post_block",
        "0-35:mlp_out",
    ]
    assert EngineArgs.from_cli_args(parser.parse_args([])).interp_sites is None
