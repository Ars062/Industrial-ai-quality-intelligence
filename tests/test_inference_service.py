from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.vision.inference_service import PatchCoreInferenceService
from src.vision.patchcore_service import CHECKPOINT_PATH, PROJECT_ROOT


@dataclass
class FakeOutput:
    pred_score: torch.Tensor
    pred_label: torch.Tensor | None
    anomaly_map: torch.Tensor


class CountingTransform:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return image * 1.0


class FakeDataset:
    def __init__(self, path: str | Path, transform: CountingTransform | None = None) -> None:
        self.path = path
        self.transform = transform

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> SimpleNamespace:
        del index
        image = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 8, 8) / 100.0
        if self.transform is not None:
            image = self.transform(image)
        return SimpleNamespace(image=image, image_path=str(self.path))


class FakeTorchModel:
    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []
        self.memory_bank = torch.zeros(1)

    def __call__(self, tensor: torch.Tensor) -> FakeOutput:
        self.calls.append(tensor.detach().clone())
        heat = tensor.mean(dim=1, keepdim=True)
        return FakeOutput(tensor.mean(), None, heat)


class FakePostProcessor:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, output: FakeOutput) -> FakeOutput:
        self.calls += 1
        label = (output.pred_score > output.pred_score.mean()).float()
        return FakeOutput(output.pred_score, label, output.anomaly_map)


class FakePreProcessor:
    def __init__(self, transform: CountingTransform) -> None:
        self.transform = transform
        self.calls = 0

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        del batch
        self.calls += 1
        raise AssertionError("model.forward pre-processing must not run during app inference")


class FakeModel:
    def __init__(self) -> None:
        self.transform = CountingTransform()
        self.pre_processor = FakePreProcessor(self.transform)
        self.torch_model = FakeTorchModel()
        self.model = self.torch_model
        self.post_processor = FakePostProcessor()

    def __call__(self, tensor: torch.Tensor) -> FakeOutput:
        del tensor
        raise AssertionError("full AnomalibModule.forward must not run during app inference")


class InferenceServicePreprocessingTests(unittest.TestCase):
    def test_preprocessing_happens_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "sample.png"
            Image.new("RGB", (16, 16), (10, 20, 30)).save(image_path)

            service = PatchCoreInferenceService(checkpoint=CHECKPOINT_PATH, image_size=(8, 8))
            fake_model = FakeModel()
            service._model = fake_model
            service._device = torch.device("cpu")

            created: list[FakeDataset] = []

            def dataset_factory(path: str | Path, transform: CountingTransform | None = None) -> FakeDataset:
                dataset = FakeDataset(path, transform)
                created.append(dataset)
                return dataset

            with patch("src.vision.inference_service.PredictDataset", side_effect=dataset_factory):
                result = service.predict_file(image_path, output_dir=root / "out")

            self.assertEqual(fake_model.transform.calls, 1)
            self.assertEqual(fake_model.pre_processor.calls, 0)
            self.assertEqual(fake_model.post_processor.calls, 1)
            self.assertEqual(len(fake_model.torch_model.calls), 1)
            self.assertEqual(tuple(fake_model.torch_model.calls[0].shape), (1, 3, 8, 8))
            self.assertEqual(len(created), 1)
            self.assertIs(created[0].transform, fake_model.transform)

            map_path = Path(result.anomaly_map)
            if not map_path.is_absolute():
                map_path = PROJECT_ROOT / map_path
            array = np.asarray(Image.open(map_path))
            self.assertEqual(array.shape, (8, 8))
            self.assertGreater(int(array.max()), int(array.min()))
            self.assertGreater(float((array > 0).mean()), 0.1)
            self.assertIsInstance(result.pred_label, int)
            staged = [path for path in (root / "out").rglob("*.tmp")]
            self.assertEqual(staged, [])


class Resize:
    def __init__(self, size: list[int]) -> None:
        self.size = size


class WrongShapeDataset:
    def __init__(self, path: str | Path, transform: CountingTransform | None = None) -> None:
        self.path = path
        self.transform = transform

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> SimpleNamespace:
        del index
        return SimpleNamespace(image=torch.zeros(2, 3, 8, 8))


class IncompatibleFakeModel:
    def __init__(self) -> None:
        self.pre_processor = SimpleNamespace(transform=SimpleNamespace(transforms=[Resize([256, 256])]))
        self.model = SimpleNamespace(memory_bank=None)
        self.post_processor = FakePostProcessor()


class SizeMismatchFakeModel:
    def __init__(self) -> None:
        self.pre_processor = SimpleNamespace(transform=SimpleNamespace(transforms=[Resize([256, 256])]))
        self.model = SimpleNamespace(memory_bank=torch.zeros(1))
        self.post_processor = FakePostProcessor()


class InferenceServiceErrorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.image = self.root / "valid.png"
        Image.new("RGB", (16, 16), (20, 40, 60)).save(self.image)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def service(self) -> PatchCoreInferenceService:
        return PatchCoreInferenceService(checkpoint=CHECKPOINT_PATH, image_size=(8, 8), accelerator="cpu")

    def test_missing_file_and_extension_are_rejected(self) -> None:
        service = self.service()
        with self.assertRaises(FileNotFoundError):
            service.predict_file(self.root / "absent.png", output_dir=self.root / "out_missing")
        unsupported = self.root / "sample.txt"
        unsupported.write_bytes(b"not an image")
        with self.assertRaises(ValueError):
            service.predict_file(unsupported, output_dir=self.root / "out_extension")
        self.assertFalse((self.root / "out_missing").exists())
        self.assertFalse((self.root / "out_extension").exists())

    def test_corrupt_and_empty_images_are_normalized_and_logged(self) -> None:
        service = self.service()
        corrupt = self.root / "corrupt.png"
        corrupt.write_bytes(b"not an image")
        empty = self.root / "empty.png"
        empty.write_bytes(b"")
        with self.assertLogs("src.vision.inference_service", level="WARNING") as logs:
            with self.assertRaises(ValueError):
                service.predict_file(corrupt, output_dir=self.root / "out_corrupt")
        self.assertIn("Rejected invalid image", logs.output[0])
        with self.assertRaises(ValueError):
            service.predict_file(empty, output_dir=self.root / "out_empty")
        self.assertFalse((self.root / "out_corrupt").exists())
        self.assertFalse((self.root / "out_empty").exists())

    def test_invalid_tensor_shape_is_rejected_before_artifacts_are_created(self) -> None:
        service = self.service()
        service._model = FakeModel()
        service._device = torch.device("cpu")
        output_root = self.root / "out_shape"
        with patch("src.vision.inference_service.PredictDataset", side_effect=WrongShapeDataset):
            with self.assertRaises(ValueError):
                service.predict_file(self.image, output_dir=output_root)
        self.assertFalse(output_root.exists())

    def test_checkpoint_disappears_after_construction(self) -> None:
        checkpoint = self.root / "deleted.ckpt"
        checkpoint.write_bytes(b"placeholder")
        service = PatchCoreInferenceService(checkpoint=checkpoint, image_size=(8, 8), accelerator="cpu")
        checkpoint.unlink()
        with self.assertRaises(FileNotFoundError):
            service.predict_file(self.image, output_dir=self.root / "out_checkpoint")

    def test_checkpoint_load_failure_is_normalized_and_logged(self) -> None:
        service = self.service()
        with (
            patch("src.vision.inference_service.build_model", side_effect=RuntimeError("internal detail")),
            self.assertLogs("src.vision.inference_service", level="ERROR") as logs,
        ):
            with self.assertRaises(RuntimeError) as context:
                service.predict_file(self.image, output_dir=self.root / "out_load")
        self.assertNotIn("internal detail", str(context.exception))
        self.assertTrue(any("Failed to load PatchCore checkpoint" in line for line in logs.output))
        self.assertFalse((self.root / "out_load").exists())

    def test_incompatible_checkpoints_are_rejected(self) -> None:
        for fake_model, expected in (
            (IncompatibleFakeModel(), "memory bank"),
            (SizeMismatchFakeModel(), "does not match configured image size"),
        ):
            with self.subTest(expected=expected):
                service = self.service()
                service._model = fake_model
                service._device = torch.device("cpu")
                with self.assertRaisesRegex(RuntimeError, expected):
                    service.predict_file(self.image, output_dir=self.root / f"out_{expected[:4]}")

    def test_failed_artifact_write_removes_staged_files_and_new_dirs(self) -> None:
        service = self.service()
        service._model = FakeModel()
        service._device = torch.device("cpu")
        output_root = self.root / "out_stage"
        with (
            patch("src.vision.inference_service.PredictDataset", side_effect=FakeDataset),
            patch("src.vision.inference_service.Image.blend", side_effect=OSError("write failed")),
        ):
            with self.assertRaises(RuntimeError):
                service.predict_file(self.image, output_dir=output_root)
        self.assertFalse(output_root.exists())


if __name__ == "__main__":
    unittest.main()
