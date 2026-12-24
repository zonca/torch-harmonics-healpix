"""Run the main() of a script of paper/ inside the tests."""

import sys
from unittest import mock


def run_main(module, *args):
    """Call module.main() with the given command-line arguments."""
    with mock.patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()
