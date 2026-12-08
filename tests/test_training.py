from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.train_patchcore_categories as training


class FakeSplit:
    def __init__(self, labels: list[str]) -> None:
        self.samples = {"label": np.asarray(labels)}

    def __len__(self) -> int:
        return len(self.samples["label"])


class FakeDataModule:
    def __init__(self, **_: object) -> None:
        self.setup_stages: list[str] = []
        self.train_data = FakeSplit(["good", "good"])
        self.val_data = FakeSplit(["good", "good"])

    def setup(self, stage: str) -> None:
        self.setup_stages.append(stage)
        if stage == "test":
            self.test_data = FakeSplit(["good", "bent"])

    def val_dataloader(self) -> str:
        return "validation"

    def test_dataloader(self) -> str:
        return "test"


class FakeEngine:
    def __init__(self, **_: object) -> None:
        self.fit_calls: list[tuple[object, object]] = []
        self.predict_calls: list[str] = []
        self.trainer = SimpleNamespace(
            save_checkpoint=lambda path: Path(path).write_bytes(b"fake checkpoint"),
        )

    def train(self, **_: object) -> None:
        raise AssertionError("Engine.train also evaluates the test split.")

    def fit(self, model: object, datamodule: object) -> None:
        self.fit_calls.append((model, datamodule))

    def predict(
        self,
        model: object,
        dataloaders: str,
        return_predictions: bool,
    ) -> list[SimpleNamespace]:
        assert return_predictions
        self.predict_calls.append(dataloaders)
        if dataloaders == "validation":
            scores, labels = [0.1, 0.2], [0, 0]
        else:
            scores, labels = [0.1, 0.8], [0, 1]
        return [
            SimpleNamespace(
                pred_score=torch.tensor(scores),
                gt_label=torch.tensor(labels),
            ),
        ]


def test_training_uses_fit_and_only_explicitly_predicts_test_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data" / "mvtec_ad" / "grid" / "train" / "good"
    data_root.mkdir(parents=True)
    (tmp_path / "artifact_manifest.json").write_text(
        '{"additional_categories":{}}',
        encoding="utf-8",
    )
    engines: list[FakeEngine] = []

    def make_engine(**kwargs: object) -> FakeEngine:
        engine = FakeEngine(**kwargs)
        engines.append(engine)
        return engine

    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(training, "MVTecAD", FakeDataModule)
    monkeypatch.setattr(training, "Engine", make_engine)
    monkeypatch.setattr(training, "build_model", lambda: object())
    monkeypatch.setattr(training, "seed_everything", lambda *args, **kwargs: None)

    result = training.train_category("grid")

    assert len(engines) == 1
    assert len(engines[0].fit_calls) == 1
    assert engines[0].predict_calls == ["validation", "test"]
    assert result["test"]["image_count"] == 2
    assert np.isclose(result["test"]["threshold"], 0.2)
