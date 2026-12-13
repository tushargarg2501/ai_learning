from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langfuse import get_client

from config import settings


@contextmanager
def observation(
    name: str,
    *,
    as_type: str = "span",
    **attributes: Any,
) -> Iterator[Any | None]:
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        yield None
        return

    client = get_client()
    with client.start_as_current_observation(
        name=name,
        as_type=as_type,
        **attributes,
    ) as span:
        yield span
