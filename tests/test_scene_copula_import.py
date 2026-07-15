import subprocess
import sys
import unittest


class SceneCopulaImportTest(unittest.TestCase):
    def test_scene_copula_module_imports_in_fresh_interpreter(self):
        result = subprocess.run(
            [sys.executable, "-c", "import src.smart.modules.scene_copula"],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
