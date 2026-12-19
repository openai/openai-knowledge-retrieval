from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator, TypeVar

R = TypeVar("R")


def run_model_batch(
    work: Callable[[int], R], count: int, *, workers: int | None = None
) -> Iterator[R]:
    """Use the first request to check access, then yield all results in input order."""
    if count <= 0:
        return
    yield work(0)
    if count > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            yield from executor.map(work, range(1, count))
