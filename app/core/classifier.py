import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from app.core.pii_masker import mask_pii

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = BASE_DIR / "data" / "synthetic_dataset.json"
EVAL_PATH = BASE_DIR / "data" / "eval_dataset.json"
MODELS_DIR = BASE_DIR / "data" / "models"
MODEL_PATH = MODELS_DIR / "classifier_latest.joblib"

DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "default": {"high": 0.70, "low": 0.45},
    "complaint": {"high": 0.85, "low": 0.50},
}


@dataclass
class ClassificationResult:
    category: str
    confidence: float
    route_mode: str            # auto | operator_suggest | operator_manual
    high_threshold: float
    low_threshold: float
    top_features: list[str]
    model_version: str
    probabilities: dict[str, float]


class RequestClassifier:
    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.version: str = "untrained"
        self.metrics: dict[str, float] = {}

    def _build_pipeline(self) -> Pipeline:
        # Комбинация словесных и символьных n-грамм (устойчивость к падежам и опечаткам в русском языке)
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3500)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=6000)),
            ]
        )
        return Pipeline(
            [
                ("features", features),
                ("clf", LogisticRegression(C=8.0, max_iter=1000, random_state=42)),
            ]
        )

    def _evaluate_pipeline(self, pipe: Pipeline) -> tuple[float, float]:
        """Считает accuracy и F1-macro на независимой контрольной выборке eval_dataset.json."""
        if EVAL_PATH.exists():
            eval_records = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
            x_eval = [mask_pii(f"{r['subject']} {r['text']}").masked_text for r in eval_records]
            y_eval = [r["category"] for r in eval_records]
            y_pred = pipe.predict(x_eval)
            return (
                round(float(accuracy_score(y_eval, y_pred)), 4),
                round(float(f1_score(y_eval, y_pred, average="macro")), 4),
            )
        return 0.0, 0.0

    def evaluate_current(self) -> dict[str, float]:
        if self.pipeline is None:
            self.load_or_train()
        assert self.pipeline is not None
        acc, f1 = self._evaluate_pipeline(self.pipeline)
        return {"accuracy": acc, "f1_macro": f1}

    def train(self, version: str = "ml-v1") -> dict:
        """Базовое обучение на синтетическом датасете."""
        if not DATASET_PATH.exists():
            raise FileNotFoundError(f"Не найден датасет: {DATASET_PATH}")

        raw_records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        texts = [mask_pii(f"{r['subject']} {r['text']}").masked_text for r in raw_records]
        labels = [r["category"] for r in raw_records]

        pipe = self._build_pipeline()
        if EVAL_PATH.exists():
            pipe.fit(texts, labels)
            acc, f1 = self._evaluate_pipeline(pipe)
        else:
            x_tr, x_te, y_tr, y_te = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
            pipe.fit(x_tr, y_tr)
            y_pred = pipe.predict(x_te)
            acc = round(float(accuracy_score(y_te, y_pred)), 4)
            f1 = round(float(f1_score(y_te, y_pred, average="macro")), 4)
            pipe.fit(texts, labels)

        self.pipeline = pipe
        self.version = version
        self.metrics = {"accuracy": acc, "f1_macro": f1, "samples": len(texts)}

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "version": self.version, "metrics": self.metrics},
            MODEL_PATH,
        )
        return {"version": self.version, **self.metrics}

    def retrain_with_corrections(
        self,
        corrections: list[dict],
        correction_weight: float = 3.0,
    ) -> dict:
        """
        Т5: дообучение на проверенных исправлениях человека с замером качества ДО и ПОСЛЕ.
        Если F1-macro деградирует > 0.01, новая версия отклоняется (защита от закрепления ошибок).
        """
        if self.pipeline is None:
            self.load_or_train()

        before = self.evaluate_current()
        base_records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

        texts = [mask_pii(f"{r['subject']} {r['text']}").masked_text for r in base_records]
        labels = [r["category"] for r in base_records]
        weights = [1.0] * len(base_records)

        for corr in corrections:
            texts.append(f"{corr['subject']} {corr['masked_text']}")
            labels.append(corr["correct_category"])
            weights.append(correction_weight)

        candidate = self._build_pipeline()
        candidate.fit(texts, labels, clf__sample_weight=weights)

        after_acc, after_f1 = self._evaluate_pipeline(candidate)
        new_version = f"ml-v{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

        accepted = after_f1 >= (before["f1_macro"] - 0.01)
        if accepted:
            self.pipeline = candidate
            self.version = new_version
            self.metrics = {
                "accuracy": after_acc,
                "f1_macro": after_f1,
                "samples": len(texts),
                "corrections": len(corrections),
            }
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            bundle = {"pipeline": self.pipeline, "version": self.version, "metrics": self.metrics}
            joblib.dump(bundle, MODEL_PATH)
            joblib.dump(bundle, MODELS_DIR / f"{new_version}.joblib")
            note = "Новая версия модели принята и активирована"
        else:
            note = "Откат: качество на контрольной выборке снизилось ниже допустимого порога"

        return {
            "version": new_version if accepted else self.version,
            "base_samples": len(base_records),
            "correction_samples": len(corrections),
            "accuracy_before": before["accuracy"],
            "f1_before": before["f1_macro"],
            "accuracy_after": after_acc,
            "f1_after": after_f1,
            "accepted": accepted,
            "note": note,
        }

    def load_or_train(self) -> None:
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            pipe = bundle.get("pipeline")
            # Если сохранена старая модель без FeatureUnion, переобучаем автоматически
            if pipe is not None and "features" in pipe.named_steps:
                self.pipeline = pipe
                self.version = bundle["version"]
                self.metrics = bundle.get("metrics", {})
                return
        self.train(version="ml-v1")

    def predict(
        self,
        masked_text: str,
        thresholds: dict[str, dict[str, float]] | None = None,
    ) -> ClassificationResult:
        if self.pipeline is None:
            self.load_or_train()

        assert self.pipeline is not None
        probs = self.pipeline.predict_proba([masked_text])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(np.argmax(probs))
        best_cat = str(classes[best_idx])
        best_conf = round(float(probs[best_idx]), 4)

        cfg = thresholds or DEFAULT_THRESHOLDS
        cat_cfg = cfg.get(best_cat, cfg["default"])
        high_th = float(cat_cfg["high"])
        low_th = float(cat_cfg["low"])

        if best_conf >= high_th:
            route_mode = "auto"
        elif best_conf >= low_th:
            route_mode = "operator_suggest"
        else:
            route_mode = "operator_manual"

        features: FeatureUnion = self.pipeline.named_steps["features"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        vec = features.transform([masked_text])
        feature_names = features.get_feature_names_out()
        coefs = clf.coef_[best_idx]

        word_contribs: list[tuple[float, str]] = []
        char_contribs: list[tuple[float, str]] = []
        for col_idx, val in zip(vec.indices, vec.data):
            score = float(val * coefs[col_idx])
            if score <= 0:
                continue
            fname = str(feature_names[col_idx])
            if fname.startswith("word__"):
                word_contribs.append((score, fname.removeprefix("word__")))
            elif fname.startswith("char__"):
                char_contribs.append((score, fname.removeprefix("char__").strip()))

        word_contribs.sort(reverse=True)
        char_contribs.sort(reverse=True)
        top_features = [w for _, w in word_contribs[:5]]
        if len(top_features) < 3:
            for _, ch in char_contribs:
                if ch and ch not in top_features:
                    top_features.append(ch)
                if len(top_features) >= 5:
                    break

        return ClassificationResult(
            category=best_cat,
            confidence=best_conf,
            route_mode=route_mode,
            high_threshold=high_th,
            low_threshold=low_th,
            top_features=top_features,
            model_version=self.version,
            probabilities={str(c): round(float(p), 4) for c, p in zip(classes, probs)},
        )


classifier = RequestClassifier()


if __name__ == "__main__":
    info = classifier.train(version="ml-v1")
    print("Честная оценка ml-v1 (word + char_wb) на независимой выборке eval_dataset.json:", info)