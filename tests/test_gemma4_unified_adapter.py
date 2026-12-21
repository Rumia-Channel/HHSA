from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhsa.adapters.hybrid import Gemma4Adapter


def test_gemma4_unified_conditional_root_resolves_language_model():
    target = object()
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified"), model=SimpleNamespace(language_model=target))
    assert Gemma4Adapter()._decoder(model) is target  # type: ignore[arg-type]


def test_gemma4_unified_text_root_resolves_model():
    target = object()
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified_text"), model=target)
    assert Gemma4Adapter()._decoder(model) is target  # type: ignore[arg-type]


def test_existing_gemma4_types_still_resolve_and_unknown_types_raise():
    target = object()
    assert Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4"), model=SimpleNamespace(language_model=target))) is target  # type: ignore[arg-type]
    assert Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4_text"), model=target)) is target  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified_extra"), model=SimpleNamespace()))  # type: ignore[arg-type]
