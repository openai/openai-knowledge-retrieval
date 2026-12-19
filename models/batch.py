from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterator, TypeVar

R = TypeVar("R")


def run_model_batch(
    work: Callable[[int], R], count: int, *, workers: int | None = None
) -> Iterator[R]:
    """Finish and reuse the first real request before starting concurrent work."""
    if count <= 0:
        return
    yield work(0)
    if count > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(work, i) for i in range(1, count)]
            for future in as_completed(futures):
                yield future.result()
