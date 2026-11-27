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
from sklearn.pipeline import Pipeline

from app.core.pii_masker import mask_pii

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = BASE_DIR / "data" / "synthetic_dataset.json"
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
    route_mode: str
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

    def train(
        self,
        extra_samples: list[dict] | None = None,
        version: str | None = None,
    ) -> dict:
        """Обучает TF-IDF + LogisticRegression на датасете (+ проверенных исправлениях на Шаге 3)."""
        if not DATASET_PATH.exists():
            raise FileNotFoundError(f"Не найден датасет: {DATASET_PATH}")

        raw_records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        if extra_samples:
            raw_records = raw_records + extra_samples


        texts = [mask_pii(f"{r['subject']} {r['text']}").masked_text for r in raw_records]
        labels = [r["category"] for r in raw_records]

        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )

        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000)),
                ("clf", LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(x_train, y_train)

        y_pred = pipe.predict(x_test)
        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        f1 = round(float(f1_score(y_test, y_pred, average="macro")), 4)


        pipe.fit(texts, labels)

        self.pipeline = pipe
        self.version = version or f"ml-v{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        self.metrics = {"accuracy": acc, "f1_macro": f1, "samples": len(texts)}

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "version": self.version, "metrics": self.metrics},
            MODEL_PATH,
        )
        return {"version": self.version, **self.metrics}

    def load_or_train(self) -> None:
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.pipeline = bundle["pipeline"]
            self.version = bundle["version"]
            self.metrics = bundle.get("metrics", {})
        else:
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
        high_th = cat_cfg["high"]
        low_th = cat_cfg["low"]

        if best_conf >= high_th:
            route_mode = "auto"
        elif best_conf >= low_th:
            route_mode = "operator_suggest"
        else:
            route_mode = "operator_manual"


        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        vec = vectorizer.transform([masked_text])
        feature_names = vectorizer.get_feature_names_out()
        coefs = clf.coef_[best_idx]

        contributions = []
        for col_idx, val in zip(vec.indices, vec.data):
            score = float(val * coefs[col_idx])
            if score > 0:
                contributions.append((score, str(feature_names[col_idx])))
        contributions.sort(reverse=True)
        top_features = [word for _, word in contributions[:5]]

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
    print("Модель обучена:", info)

    samples = [
        "Не могу войти в кабинет по договору ДГ-2026-104, выдаёт ошибку 502. Тел +375291112233",
        "Жалоба! Списали 120 BYN дважды по договору 482910-Б, Иванов Иван Иванович требует возврат!",
        "Добрый день, тут непонятная ситуация с нашим взаимодействием, прошу связаться.",
    ]
    for s in samples:
        m = mask_pii(s)
        res = classifier.predict(m.masked_text)
        print("\nИсходник:", s)
        print("Маскирован:", m.masked_text, "| Скрыто ПД:", m.found_types)
        print(
            f"Категория: {res.category} | Уверенность: {res.confidence} "
            f"(пороги {res.low_threshold}/{res.high_threshold}) -> {res.route_mode}"
        )
        print("Ключевые признаки (для Т8):", res.top_features)