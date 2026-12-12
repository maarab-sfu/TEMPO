"""An expired Hugging Face login on the machine must not stop the public models loading."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ("import src.embeddings.clip_encoder\n"
        "from huggingface_hub.utils import build_hf_headers\n"
        "print('authorization' in build_hf_headers())")


class StoredLoginTest(unittest.TestCase):
    def sends_login(self, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
        env.update(HF_TOKEN="hf_expired", **extra)
        result = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=env,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip().splitlines()[-1]

    def test_stored_login_is_not_sent(self):
        self.assertEqual(self.sends_login(), "False")

    def test_user_setting_wins(self):
        self.assertEqual(self.sends_login(HF_HUB_DISABLE_IMPLICIT_TOKEN="0"), "True")


if __name__ == "__main__":
    unittest.main()
