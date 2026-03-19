from pathlib import Path
import yaml

from core.cnn4 import CNN4
from core.efficientnet import EfficientNetB0Model
from core.resnet50 import ResNet50Model
from core.vgg16 import VGG16Model

MODEL_CLASS_REGISTRY = {
    "CNN4": CNN4,
    "VGG16Model": VGG16Model,
    "ResNet50Model": ResNet50Model,
    "EfficientNetB0Model": EfficientNetB0Model
}

CONFIG_PATH = Path(__file__).resolve().parent / "models_config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)


def build_model(model_name, override_num_classes=None):
    cfg = CONFIG["models"][model_name]
    cls = MODEL_CLASS_REGISTRY[cfg["class"]]
    kwargs = cfg["kwargs"].copy()
    train_kwargs = CONFIG["training"].copy()
    feature_modes = cfg.get("feature_modes", [])

    if override_num_classes is not None:
        kwargs["num_classes"] = override_num_classes

    model = cls(**kwargs)
    return model, train_kwargs, feature_modes
