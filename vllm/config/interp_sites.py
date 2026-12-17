# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine-wide allowlist of interpretability sites (``--interp-site``).

By default every intervention family registers at every hook of every
decoder layer: steering tables, patch tables and clamp buffers attach to all
five standard hooks, and once any capture consumer is installed the capture
op is emitted at each of them too. Each of those costs VRAM the KV cache
would otherwise get (persistent buffers, plus an out-of-place copy of the
hidden states per hook in the profiled forward and in the CUDA-graph pool).

``InterpSites`` narrows all of that to the ``(layer, hook)`` keys a
deployment declares. Sites outside the set get no buffers and no ops, so
they compile to the stock forward; requests naming them are rejected at the
frontend instead of being dropped silently by the workers.

``None`` on :attr:`VllmConfig.interp_sites` keeps the historical behaviour:
every site is available.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import get_args


class InterpSitesError(ValueError):
    """An ``--interp-site`` shorthand or a site set is malformed."""


def _hook_names() -> tuple[str, ...]:
    # Lazy: the capture types module imports torch.
    from vllm.v1.capture.types import HookName

    return get_args(HookName)


@dataclass(frozen=True)
class InterpSites:
    """A set of ``(layer, hook)`` keys where interventions may attach.

    Attributes:
        keys: The allowed ``(layer_index, hook_name)`` pairs.
    """

    keys: frozenset[tuple[int, str]]

    def __post_init__(self) -> None:
        if not self.keys:
            raise InterpSitesError(
                "interp_sites must allow at least one (layer, hook) site; "
                "leave it unset to allow every site"
            )
        valid = frozenset(_hook_names())
        for layer, hook in self.keys:
            if type(layer) is not int or layer < 0:
                raise InterpSitesError(
                    f"interp site layer must be a non-negative int, got {layer!r}"
                )
            if hook not in valid:
                raise InterpSitesError(
                    f"interp site hook {hook!r} is not a hook name; valid "
                    f"hooks: {sorted(valid)}"
                )

    def allows(self, layer: int, hook: str) -> bool:
        return (layer, hook) in self.keys

    def hooks_at(self, layer: int) -> frozenset[str]:
        """Hook names allowed at *layer* (empty when the layer is excluded)."""
        return frozenset(h for (lyr, h) in self.keys if lyr == layer)

    def missing(self, keys: Iterable[tuple[int, str]]) -> list[tuple[int, str]]:
        """The keys in *keys* this set does not allow, sorted."""
        return sorted(set(keys) - self.keys)

    def shorthands(self) -> list[str]:
        """Canonical ``"layer:hook"`` strings, sorted."""
        return [f"{layer}:{hook}" for layer, hook in sorted(self.keys)]

    def compute_hash(self) -> str:
        """Stable digest: the set decides which buffers and ops get compiled."""
        text = ",".join(self.shorthands())
        return hashlib.sha256(text.encode()).hexdigest()


def _parse_layers(text: str, shorthand: str, num_layers: int) -> range:
    if text == "all":
        return range(num_layers)
    if "-" in text:
        lo_str, hi_str = (part.strip() for part in text.split("-", 1))
        try:
            lo, hi = int(lo_str), int(hi_str)
        except ValueError as exc:
            raise InterpSitesError(
                f"interp site {shorthand!r}: layer range must be 'A-B' with "
                "integer bounds"
            ) from exc
        if lo > hi:
            raise InterpSitesError(
                f"interp site {shorthand!r}: layer range {lo}-{hi} is empty"
            )
    else:
        try:
            lo = hi = int(text)
        except ValueError as exc:
            raise InterpSitesError(
                f"interp site {shorthand!r}: layer must be an int, 'A-B' or 'all'"
            ) from exc
    if lo < 0 or hi >= num_layers:
        raise InterpSitesError(
            f"interp site {shorthand!r} references layers outside the model's "
            f"[0, {num_layers}) layers"
        )
    return range(lo, hi + 1)


def parse_interp_sites(shorthands: Iterable[str], num_layers: int) -> InterpSites:
    """Expand ``--interp-site`` shorthands into an :class:`InterpSites`.

    Forms (``hook`` is a hook name, or ``all`` for every hook name; a model
    only ever registers the hooks it wires, so ``all`` never adds buffers a
    model lacks):

    - ``"L:hook"``   — one site.
    - ``"A-B:hook"`` — ``hook`` on layers ``A`` through ``B`` inclusive.
    - ``"all:hook"`` — ``hook`` on every layer.
    - ``"L:all"`` / ``"all:all"`` — every hook on the selected layers.

    Raises:
        InterpSitesError: A shorthand is malformed, names an unknown hook or
            a layer outside ``[0, num_layers)``, or nothing was given.
    """
    hook_names = _hook_names()
    keys: set[tuple[int, str]] = set()
    for shorthand in shorthands:
        text = shorthand.strip()
        if ":" not in text:
            raise InterpSitesError(
                f"interp site {shorthand!r} must be 'layer:hook' (e.g. "
                "'12:post_block', '0-35:post_block', 'all:post_block')"
            )
        layer_text, hook_text = (part.strip() for part in text.split(":", 1))
        if hook_text == "all":
            hooks: tuple[str, ...] = hook_names
        elif hook_text in hook_names:
            hooks = (hook_text,)
        else:
            raise InterpSitesError(
                f"interp site {shorthand!r} names unknown hook {hook_text!r}; "
                f"valid hooks: {sorted(hook_names)} or 'all'"
            )
        for layer in _parse_layers(layer_text, shorthand, num_layers):
            keys.update((layer, hook) for hook in hooks)
    return InterpSites(frozenset(keys))
