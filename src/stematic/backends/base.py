from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

from stematic.domain import SeparationRequest, SeparationResult

ProgressCallback = Callable[[float | None, str], None]


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    backend_id: str
    supports_source_queries: bool
    variable_output_count: bool
    output_formats: tuple[str, ...]


class SeparatorBackend(ABC):
    """Owned inference seam; UI and worker protocol do not depend on vendor APIs."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        raise NotImplementedError

    @abstractmethod
    def separate(
        self,
        request: SeparationRequest,
        report_progress: ProgressCallback,
    ) -> SeparationResult:
        raise NotImplementedError
