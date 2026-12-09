import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preflight import validate_gpu, verify_teacher

class PreflightTest(unittest.TestCase):
    def test_gpu_rejects_wrong_name_or_partition(self):
        name = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
        validate_gpu(name, 97887, name, 95 * 1024**3)
        for args in [('NVIDIA T4', 97887, 'NVIDIA T4', 95 * 1024**3), (name, 24576, name, 24 * 1024**3), (name, 97887, name, 24 * 1024**3)]:
            with self.assertRaises(ValueError):
                validate_gpu(*args)

    def test_teacher_missing_or_changed_fails(self):
        with tempfile.TemporaryDirectory() as d:
            expected = {'model.safetensors': hashlib.sha256(b'correct').hexdigest()}
            with self.assertRaises(ValueError): verify_teacher(Path(d), expected)
            (Path(d) / 'model.safetensors').write_bytes(b'wrong')
            with self.assertRaises(ValueError): verify_teacher(Path(d), expected)
            (Path(d) / 'model.safetensors').write_bytes(b'correct')
            verify_teacher(Path(d), expected)

if __name__ == '__main__': unittest.main()
