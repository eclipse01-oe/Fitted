"""Static syntax checks for scripts executed by Blender's embedded Python.

These tests intentionally do not import bpy, so they can run with the normal
backend Python interpreter before launching Blender.
"""

import ast
from pathlib import Path
import unittest


BLENDER_SCRIPTS = (
    "fit_grment.py",
    "import_pattern_geometry.py",
    "assemble_mens_xl_shirt.py",
    "assemble_image_guided_garment.py",
)


class BlenderScriptSyntaxTests(unittest.TestCase):
    def test_blender_scripts_parse_as_python(self) -> None:
        script_dir = Path(__file__).resolve().parent

        for filename in BLENDER_SCRIPTS:
            with self.subTest(script=filename):
                source_path = script_dir / filename
                source = source_path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(source_path))


if __name__ == "__main__":
    unittest.main()
