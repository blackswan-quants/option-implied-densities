import inspect

import pytest

from oid import interface


def test_interface_reexports_every_name() -> None:
    for name in interface.__all__:
        assert hasattr(interface, name), name


@pytest.mark.parametrize(
    "name",
    [n for n in interface.__all__ if inspect.isfunction(getattr(interface, n))],
)
def test_stubs_live_outside_interface(name: str) -> None:
    func = getattr(interface, name)
    assert func.__module__ != "oid.interface"
