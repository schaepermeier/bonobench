"Tests that import of experimental setups works as expected"
import unittest

from bonobench.experimental_setups import get_telo26_setup


class TestTELO26(unittest.TestCase):
    "Tests the telo26 experimental setup creation"

    def test_get_telo26_setup(self):
        """Test that the correct number of problems is created."""
        
        telo26_setup = get_telo26_setup()

        self.assertTrue(len(telo26_setup) == 1500)

