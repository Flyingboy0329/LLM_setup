"""Shared model root resolution and backend-isolated model scanning tests (R4)."""
import json
import tempfile
import unittest
from pathlib import Path

from core.model_scanner import (
    DEFAULT_MODELS_DIR,
    is_strata_model_dir,
    resolve_models_root,
    scan_llama_models,
    scan_strata_models,
)


class ModelScannerTests(unittest.TestCase):
    def test_resolve_models_root_uses_custom_dir_or_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "CustomModels"
            self.assertEqual(
                resolve_models_root({"custom_models_dir": f"  {custom_dir}  "}),
                custom_dir,
            )

        for empty_settings in (
            None,
            {},
            {"custom_models_dir": ""},
            {"custom_models_dir": "   "},
            {"custom_models_dir": None},
        ):
            with self.subTest(settings=empty_settings):
                self.assertEqual(resolve_models_root(empty_settings), DEFAULT_MODELS_DIR)

    def test_shared_root_mixed_layouts_zero_cross_contamination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Valid top-level .gguf models
            gguf_main = root / "Qwen3.8-35B-A3B-Q4_K_M.gguf"
            gguf_upper = root / "Small-Test-Model.GGUF"
            gguf_main.write_bytes(b"GGUF" + b"\x00" * 64)
            gguf_upper.write_bytes(b"GGUF" + b"\x00" * 32)

            # 2. mmproj files (must be excluded from llama model list and strata list)
            (root / "mmproj-BF16.gguf").write_bytes(b"MMPROJ")
            (root / "MMPROJ-qwen-vl.GGUF").write_bytes(b"MMPROJ")

            # 3. Pure GGUF subdirectory (must be excluded from both lists)
            gguf_subdir = root / "unsloth__gpt-oss-20b-GGUF"
            gguf_subdir.mkdir()
            (gguf_subdir / "gpt-oss-20b-Q4_K_M.gguf").write_bytes(b"GGUF")

            # 4. Strata pack directory (index.txt + dense.bin) directly under root and under packs/
            pack_dir = root / "qwen4-pack-direct"
            (pack_dir / "tokenizer").mkdir(parents=True)
            (pack_dir / "index.txt").write_text("pack index", encoding="utf-8")
            (pack_dir / "dense.bin").write_bytes(b"\x01" * 128)
            (pack_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

            nested_pack = root / "packs" / "nested-pack-model"
            nested_pack.mkdir(parents=True)
            (nested_pack / "index.txt").write_text("nested pack", encoding="utf-8")
            (nested_pack / "dense.bin").write_bytes(b"\x02" * 128)

            # 5. .strata native container directory
            strata_container = root / "native-strata-container"
            strata_container.mkdir()
            (strata_container / "qwen-model.strata").write_bytes(b"STRATA")

            # Non-primary auxiliary .strata directory (vision/mtp only -> must NOT match)
            aux_strata_dir = root / "aux-vision-only"
            aux_strata_dir.mkdir()
            (aux_strata_dir / "model-vision.strata").write_bytes(b"VIS")
            (aux_strata_dir / "model-mtp.strata").write_bytes(b"MTP")

            # 6. config.json + .safetensors directory
            safetensors_dir = root / "hf-safetensors-model"
            safetensors_dir.mkdir()
            (safetensors_dir / "config.json").write_text(
                json.dumps({"architectures": ["Qwen2ForCausalLM"]}),
                encoding="utf-8",
            )
            (safetensors_dir / "model-00001-of-00002.safetensors").write_bytes(b"SAFETENSORS")

            # 7. strata-*.json run-config directory (plus ignored shared-settings json)
            run_cfg_dir = root / "strata-run-config-dir"
            run_cfg_dir.mkdir()
            (run_cfg_dir / "strata-qwen4.shared-settings.json").write_text("{}", encoding="utf-8")
            (run_cfg_dir / "strata-qwen4.json").write_text(
                json.dumps({
                    "exe": "component:strata-q4-lite",
                    "model_name": "Qwen4-35B-RunCfg",
                    "args": ["--pack", str(pack_dir)],
                }),
                encoding="utf-8",
            )

            # 8. Non-model directories to ignore
            (root / "__pycache__").mkdir()
            (root / ".git").mkdir()
            (root / "empty_folder").mkdir()

            # Verify scan_llama_models returns ONLY top-level non-mmproj .gguf regular files
            llama_models = scan_llama_models(root)
            llama_names = [p.name for p in llama_models]
            self.assertEqual(
                sorted(llama_names),
                sorted(["Qwen3.8-35B-A3B-Q4_K_M.gguf", "Small-Test-Model.GGUF"]),
            )
            self.assertTrue(all(p.is_file() and p.suffix.lower() == ".gguf" for p in llama_models))

            # Verify scan_strata_models returns ONLY valid Strata dirs (zero .gguf / GGUF-only subdir)
            strata_models = scan_strata_models(root)
            strata_by_name = {entry["name"]: entry for entry in strata_models}
            self.assertEqual(
                set(strata_by_name.keys()),
                {
                    "qwen4-pack-direct",
                    "nested-pack-model",
                    "native-strata-container",
                    "hf-safetensors-model",
                    "strata-run-config-dir",
                },
            )

            self.assertEqual(strata_by_name["qwen4-pack-direct"]["kind"], "pack")
            self.assertTrue(strata_by_name["qwen4-pack-direct"]["launchable"])
            self.assertEqual(strata_by_name["nested-pack-model"]["kind"], "pack")
            self.assertTrue(strata_by_name["nested-pack-model"]["launchable"])
            self.assertEqual(strata_by_name["native-strata-container"]["kind"], "strata_file")
            self.assertTrue(strata_by_name["native-strata-container"]["launchable"])
            self.assertEqual(strata_by_name["strata-run-config-dir"]["kind"], "run_config")
            self.assertTrue(strata_by_name["strata-run-config-dir"]["launchable"])
            self.assertEqual(strata_by_name["hf-safetensors-model"]["kind"], "safetensors")
            self.assertFalse(strata_by_name["hf-safetensors-model"]["launchable"])
            self.assertIsNotNone(strata_by_name["hf-safetensors-model"]["issue"])

            # Direct rejection checks
            self.assertEqual(is_strata_model_dir(gguf_main)[:2], (False, "not_dir"))
            self.assertEqual(is_strata_model_dir(gguf_subdir)[:2], (False, "gguf_only"))
            self.assertEqual(is_strata_model_dir(aux_strata_dir)[:2], (False, "unknown"))
            self.assertEqual(is_strata_model_dir(root / "packs")[:2], (False, "excluded"))


if __name__ == "__main__":
    unittest.main()
