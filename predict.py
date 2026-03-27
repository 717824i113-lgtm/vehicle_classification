"""
Vehicle Classification - Prediction / Inference Module
Confidence-based Decision Layer:
  ≥ 0.85  → High Confidence Classification
  ≥ 0.65  → Ambiguous / Needs Review
  < 0.65  → Uncertain Prediction
"""

import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "vehicle_model.pth")
CLASSES_TXT = os.path.join(BASE_DIR, "classes.txt")

# ─── CONFIDENCE THRESHOLDS ───────────────────────────────────────────────────
# Justification:
#   ≥ 0.85 (High)   : Model is very certain — safe for automated decisions.
#   ≥ 0.65 (Review) : Model has a best guess but uncertainty is non-trivial.
#   < 0.65 (Unsure) : Prediction unreliable — human review recommended.
THRESHOLD_HIGH   = 0.85
THRESHOLD_REVIEW = 0.65

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── INFERENCE TRANSFORM ─────────────────────────────────────────────────────
def get_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ─── LOAD MODEL ──────────────────────────────────────────────────────────────
def load_model(model_path=MODEL_PATH, classes_path=CLASSES_TXT):
    """Load the trained EfficientNet-B0 model and class list."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}\n"
                                "Please run train.py first.")

    checkpoint = torch.load(model_path, map_location=DEVICE)
    classes = checkpoint.get("classes")
    if classes is None:
        if os.path.exists(classes_path):
            with open(classes_path) as f:
                classes = [l.strip() for l in f if l.strip()]
        else:
            raise FileNotFoundError("classes.txt not found and not embedded in checkpoint.")

    img_size = checkpoint.get("img_size", 224)

    # Rebuild architecture
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, len(classes)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model, classes, img_size

# ─── DECISION LAYER ──────────────────────────────────────────────────────────
def decision_label(confidence: float) -> str:
    if confidence >= THRESHOLD_HIGH:
        return "High Confidence Classification"
    elif confidence >= THRESHOLD_REVIEW:
        return "Ambiguous / Needs Review"
    else:
        return "Uncertain Prediction"

def decision_color(confidence: float) -> str:
    """Return a color hint for the UI."""
    if confidence >= THRESHOLD_HIGH:
        return "green"
    elif confidence >= THRESHOLD_REVIEW:
        return "orange"
    else:
        return "red"

# ─── AMBULANCE HEURISTIC ─────────────────────────────────────────────────────
def ambulance_heuristic(image: Image.Image) -> float:
    """
    Lightweight pixel-level heuristic: detect red/orange/white dominance
    that is commonly associated with ambulance markings.
    Returns a boost score in [0, 0.15].
    """
    img_rgb = image.convert("RGB").resize((64, 64))
    import numpy as np
    arr = np.array(img_rgb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Red pixels: R high, G & B low
    red_mask   = (r > 0.65) & (g < 0.35) & (b < 0.35)
    # White pixels: all channels high
    white_mask = (r > 0.80) & (g > 0.80) & (b > 0.80)

    red_ratio   = red_mask.mean()
    white_ratio = white_mask.mean()

    boost = min(0.15, red_ratio * 0.8 + white_ratio * 0.3)
    return float(boost)

# ─── PREDICT ─────────────────────────────────────────────────────────────────
def predict(image_path: str,
            model=None, classes=None, img_size=224,
            use_heuristic: bool = True) -> dict:
    """
    Classify a single vehicle image.

    Returns
    -------
    dict with keys:
        predicted_class  : str
        confidence       : float  (0–1)
        decision         : str    (High Confidence / Needs Review / Uncertain)
        all_probabilities: dict   {class: prob}
        heuristic_boost  : float  (ambulance heuristic score, 0 if disabled)
    """
    if model is None:
        model, classes, img_size = load_model()

    image = Image.open(image_path).convert("RGB")
    transform = get_transform(img_size)
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    all_probs = {cls: float(probs[i]) for i, cls in enumerate(classes)}

    # Ambulance heuristic boost
    heuristic_boost = 0.0
    if use_heuristic:
        boost = ambulance_heuristic(image)
        heuristic_boost = boost
        # Find ambulance class index
        for idx, cls in enumerate(classes):
            if "ambulance" in cls.lower():
                # Apply soft boost: raise ambulance prob proportionally
                probs[idx] = min(1.0, probs[idx] + boost * (1.0 - probs[idx]))
        # Re-normalize
        probs = probs / probs.sum()

    pred_idx    = int(probs.argmax())
    pred_class  = classes[pred_idx]
    confidence  = float(probs[pred_idx])

    return {
        "predicted_class":   pred_class,
        "confidence":        round(confidence, 4),
        "confidence_pct":    round(confidence * 100, 2),
        "decision":          decision_label(confidence),
        "decision_color":    decision_color(confidence),
        "all_probabilities": {cls: round(float(probs[i]), 4)
                              for i, cls in enumerate(classes)},
        "heuristic_boost":   round(heuristic_boost, 4),
    }


# ─── CLI USAGE ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    result = predict(sys.argv[1])
    print("\n============================================================")
    print(f"  Predicted Class : {result['predicted_class'].upper()}")
    print(f"  Confidence      : {result['confidence_pct']}%")
    print(f"  Decision        : {result['decision']}")
    print("------------------------------------------------------------")
    print("  All Probabilities:")
    for cls, prob in sorted(result["all_probabilities"].items(),
                            key=lambda x: -x[1]):
        bar = "▓" * int(prob * 30)
        print(f"    {cls:<12} {prob*100:6.2f}%  {bar}")
    if result["heuristic_boost"] > 0:
        print(f"\n  🚨 Ambulance heuristic boost: +{result['heuristic_boost']*100:.1f}%")
    print("============================================================\n")
