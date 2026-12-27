"""Checks that the compiled code and the Python code agree about the settings."""

import pkgutil
import unittest

from unreason import native


class Native(unittest.TestCase):
    def test_settings(self):
        """Every structure of settings in Cython has a ctypes structure of the same size."""
        for found in pkgutil.iter_modules(native.__path__):
            module = native.compiled(found.name)
            for name in getattr(module, "SETTINGS", {}):
                with self.subTest(module=found.name, structure=name):
                    native.settings(found.name, name)  # raises if the sizes differ

    def test_modules(self):
        """MODULES lists every compiled module."""
        found = {m.name for m in pkgutil.iter_modules(native.__path__)}
        self.assertEqual(found, set(native.MODULES))

    def test_functions(self):
        """Each module has the functions that it says it offers."""
        for found in pkgutil.iter_modules(native.__path__):
            module = native.compiled(found.name)
            for name in getattr(module, "__all__", []):
                self.assertTrue(callable(getattr(module, name)), f"{found.name}.{name}")


if __name__ == "__main__":
    unittest.main()
