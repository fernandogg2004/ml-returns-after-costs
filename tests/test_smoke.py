"""Scaffold checks: the package imports, and tests cannot reach the network."""

import socket

import pytest
from pytest_socket import SocketBlockedError

import project


def test_package_imports() -> None:
    assert project.__version__ == "0.1.0"


@pytest.mark.filterwarnings("ignore:A test tried to use socket.socket:UserWarning")
def test_network_is_disabled_in_tests() -> None:
    """no network calls in tests. pytest-socket must block this."""
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
