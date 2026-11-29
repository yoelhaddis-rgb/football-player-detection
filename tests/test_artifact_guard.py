import unittest

from football_audit.artifact_guard import protected_file_reason


class ProtectedArtifactGuard(unittest.TestCase):
    def test_rejects_common_media_label_and_model_artifacts(self):
        for path in (
            "frame.jpg",
            "hand_labels.xml",
            "predictions.csv",
            "predictions.txt",
            "detections.npy",
            "weights/model.engine",
            "labels/train.json",
            "nested/labels/user.json",
            "SNGS-033/Labels-GameState.json",
            "checkpoint.ckpt",
            "model.bin",
            "weights.h5",
        ):
            with self.subTest(path=path):
                self.assertIsNotNone(protected_file_reason(path, 1))

    def test_allows_small_project_configuration_and_source_files(self):
        for path in (
            "settings.json",
            "pyproject.toml",
            "README.md",
            "requirements.txt",
            "nested/requirements.txt",
        ):
            with self.subTest(path=path):
                self.assertIsNone(protected_file_reason(path, 1))

    def test_allows_only_the_listed_example_image(self):
        self.assertIsNone(protected_file_reason("docs/img/detection-example.jpg", 1))
        self.assertIsNotNone(protected_file_reason("docs/img/other.jpg", 1))
        self.assertIsNotNone(
            protected_file_reason("docs/img/detection-example.jpg", 100 * 1024 * 1024 + 1)
        )

    def test_rejects_any_tracked_file_above_the_size_limit(self):
        self.assertIsNotNone(protected_file_reason("assets/archive.bin", 100 * 1024 * 1024 + 1))
        self.assertIsNone(protected_file_reason("assets/icon.svg", 100 * 1024 * 1024))


if __name__ == "__main__":
    unittest.main()
