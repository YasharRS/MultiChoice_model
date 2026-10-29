import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vision.config import EVAL_NOISE_LEVELS, TASKS, resolve_roots
from vision.data import (
    Sample,
    build_manifest,
    get_noise_levels_from_dataset,
    parse_noise_level,
    source_image_id,
    task_manifests,
    validate_manifests,
)


class NoiseMetadataTests(unittest.TestCase):
    def test_noise_suffix_does_not_consume_viewpoint(self):
        self.assertEqual(parse_noise_level("cow1-090-000.png"), 0.0)
        self.assertEqual(parse_noise_level("pear1-022-000-0.00.jpg"), 0.0)
        self.assertEqual(parse_noise_level("cow1-090-000-0.68.jpg"), 0.68)
        self.assertEqual(source_image_id("cow1-090-000.png", "cow"), "cow/cow1-090-000")
        self.assertEqual(source_image_id("cow1-090-000-0.68.jpg", "cow"), "cow/cow1-090-000")
        self.assertEqual(source_image_id(r"C:\data\pear1-022-000-0.00.jpg", "pear"), "pear/pear1-022-000")

    def test_invalid_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_noise_level("cow1-090-000-1.25.jpg")

    def test_nested_subset_cache_order(self):
        folder = SimpleNamespace(samples=[("a.png", 0), ("b-0.68.jpg", 0), ("c-0.92.jpg", 0)])
        cache = SimpleNamespace(dataset=folder)
        subset = SimpleNamespace(dataset=cache, indices=[2, 0])
        outer_cache = SimpleNamespace(dataset=subset)
        nested = SimpleNamespace(dataset=outer_cache, indices=[1, 0, 1])
        self.assertEqual(get_noise_levels_from_dataset(nested).tolist(), [0.0, 0.92, 0.0])

    def test_subset_indices_override_borrowed_samples(self):
        base = SimpleNamespace(samples=[("a-0.68.jpg", 0), ("b-0.92.jpg", 0)])
        subset = SimpleNamespace(dataset=base, indices=[1], samples=base.samples)
        self.assertEqual(get_noise_levels_from_dataset(subset).tolist(), [0.92])

    def test_circular_wrapper_is_rejected(self):
        a = SimpleNamespace()
        b = SimpleNamespace(dataset=a)
        a.dataset = b
        with self.assertRaises(ValueError):
            get_noise_levels_from_dataset(a)

    def test_manifest_records_expose_serializable_metadata(self):
        row = Sample("/a.png", "cow/a.png", 0, "cow", "cow/a", 0.0, "train_clean")
        self.assertEqual(get_noise_levels_from_dataset([row]).tolist(), [0.0])
        self.assertEqual(row.to_dict()["source_id"], "cow/a")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture; manifest validation does not decode pixels")

    def _make_task(self, task_id="3class"):
        spec = TASKS[task_id]
        for cls in spec.classes:
            self._write(f"{spec.data_subdir}/train/{cls}/{cls}1-000-000.png")
            self._write(f"{spec.data_subdir}/test/{cls}/{cls}2-090-000-0.00.png")
            for level in EVAL_NOISE_LEVELS:
                self._write(f"{spec.data_subdir}/test_noisy/{cls}/{cls}2-090-000-{level:.2f}.jpg")
        return spec

    def test_three_class_clean_and_noisy_paths_are_distinct(self):
        spec = self._make_task()
        manifests = task_manifests(spec, self.root, strict_counts=False)
        self.assertEqual(len(manifests["test_clean"]), 3)
        self.assertEqual(len(manifests["test_noisy"]), 15)
        self.assertTrue(all("/test/" in p.path.replace("\\", "/") for p in manifests["test_clean"]))
        self.assertTrue(all("/test_noisy/" in p.path.replace("\\", "/") for p in manifests["test_noisy"]))
        self.assertEqual([p.class_name for p in manifests["test_clean"]], ["cow", "dog", "horse"])

    def test_four_class_mapping(self):
        spec = self._make_task("4class")
        manifests = task_manifests(spec, self.root, strict_counts=False)
        self.assertEqual([p.class_name for p in manifests["test_clean"]], ["car", "cow", "cup", "pear"])

    def test_manifest_uses_imagefolder_directory_order(self):
        for cls in ("car", "cow"):
            self._write(f"train/{cls}/z.png")
            self._write(f"train/{cls}/a/nested.png")
        rows = build_manifest(self.root / "train", ("car", "cow"), "train_clean")
        self.assertEqual([p.relative_path for p in rows], ["car/z.png", "car/a/nested.png", "cow/z.png", "cow/a/nested.png"])

    def test_strict_counts_rejects_incomplete_dataset(self):
        spec = self._make_task()
        with self.assertRaisesRegex(ValueError, "expected 1122"):
            task_manifests(spec, self.root)

    def test_missing_noise_level_is_rejected(self):
        spec = self._make_task()
        path = self.root / spec.data_subdir / "test_noisy/cow/cow2-090-000-0.92.jpg"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Expected one image at each"):
            task_manifests(spec, self.root, strict_counts=False)

    def test_train_test_derivative_overlap_is_rejected(self):
        spec = self._make_task()
        manifests = task_manifests(spec, self.root, strict_counts=False)
        first = manifests["train_clean"][0]
        manifests["train_clean"][0] = Sample(first.path, first.relative_path, first.label, first.class_name,
                                            manifests["test_clean"][0].source_id, 0.0, "train_clean")
        with self.assertRaisesRegex(ValueError, "TRAIN/TEST source-image overlap"):
            validate_manifests(spec, manifests, strict_counts=False)

    def test_noisy_folder_cannot_contain_unsuffixed_image(self):
        spec = self._make_task()
        self._write(f"{spec.data_subdir}/test_noisy/cow/not_noisy.png")
        with self.assertRaisesRegex(ValueError, "nonzero decimal noise suffix"):
            task_manifests(spec, self.root, strict_counts=False)

    def test_extra_class_is_rejected(self):
        spec = self._make_task()
        self._write(f"{spec.data_subdir}/test/pear/pear1-000-000.png")
        with self.assertRaisesRegex(ValueError, "Class directories"):
            task_manifests(spec, self.root, strict_counts=False)

    def test_explicit_roots_take_precedence(self):
        data = self.root / "data"
        weights = self.root / "weights"
        data.mkdir()
        weights.mkdir()
        self.assertEqual(resolve_roots(data, weights), (data.resolve(), weights.resolve()))
        with self.assertRaises(FileNotFoundError):
            resolve_roots(self.root / "missing", weights)


if __name__ == "__main__":
    unittest.main()
