"""Abstract interface for model-specific HHSA Adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from torch import nn

from hhsa.core.contracts import AttentionInputs, AttentionOutput, ModelSpec
from hhsa.core.observer import AttentionObserver

AttentionBackendFn = Callable[
    [AttentionInputs, int | None, AttentionObserver | None], AttentionOutput
]


class BaseModelAdapter(ABC):
    """Base adapter contract separating Hugging Face model specifics from HHSA Core."""

    model_family: str

    @abstractmethod
    def install(self, model: nn.Module) -> nn.Module:
        """Wrap target attention modules without mutating weights or library source."""

    @abstractmethod
    def uninstall(self, model: nn.Module) -> nn.Module:
        """Restore original attention modules and clear temporary state."""

    @abstractmethod
    def get_model_spec(self, model: nn.Module) -> ModelSpec:
        """Extract ModelSpec dynamically from model config."""

    @abstractmethod
    def set_observer(self, observer: AttentionObserver | None) -> None:
        """Attach or clear the streaming AttentionObserver."""

    def full_attention_layers(self, model: nn.Module) -> tuple[int, ...]:
        """Layers whose attention is replaced by HHSA backends.

        Default: every layer, for dense-attention hosts. Hybrid hosts override
        this so IndexerBank/training never allocate dead weights on GDN/conv layers.
        """
        num_layers = int(getattr(model.config, "num_hidden_layers"))
        return tuple(range(num_layers))

    @abstractmethod
    def set_query_chunk_size(self, chunk_size: int | None) -> None:
        """Configure query chunking size passed to Core/reference kernels."""

    @abstractmethod
    def set_attention_backend(self, backend: AttentionBackendFn) -> None:
        """Set the Core/reference attention function invoked by wrapped layers."""

    def reset_state(self) -> None:
        """Optional hook to clear adapter-held per-request/cache tracking state."""
        return None
