import pytest

from anafi_pcmd_sim.simulator import DEFAULT_FIRMWARE_CACHE


@pytest.fixture
def private_firmware() -> None:
    """For tests that resolve the default firmware image, which Git does not carry."""
    if not DEFAULT_FIRMWARE_CACHE.is_file():
        pytest.skip("requires the private ANAFI PC firmware (firmware/anafi-pc.ext2.zip)")
