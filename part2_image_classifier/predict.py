"""
Documented loading + single-image prediction snippet for Part 2's saved classifier.
This is the exact function Part 3's classify_product_image tool calls.

Usage:
    from predict import predict_image
    result = predict_image("data/sample_images/00001_Trouser.png", "../models/product_classifier.pt")
    # -> {"label": "Trouser", "confidence": 0.97}
"""
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def _build_inference_model(checkpoint):
    backbone = models.resnet18(weights=None)
    feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
    feature_extractor.load_state_dict(checkpoint["backbone_state_dict"])
    feature_extractor.eval()

    head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10))
    head.load_state_dict(checkpoint["head_state_dict"])
    head.eval()
    return feature_extractor, head


def predict_image(image_path: str, model_path: str = "../models/product_classifier.pt") -> dict:
    """Load the saved Part 2 classifier once per call and predict one image's category.

    Returns: {"label": str, "confidence": float}
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    feature_extractor, head = _build_inference_model(checkpoint)

    preprocess = transforms.Compose([
        transforms.Resize((checkpoint["img_size"], checkpoint["img_size"])),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=checkpoint["imagenet_mean"], std=checkpoint["imagenet_std"]),
    ])

    img = Image.open(image_path).convert("L")
    x = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        feats = feature_extractor(x).flatten(1)
        logits = head(feats)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])

    return {"label": checkpoint["class_names"][pred_idx], "confidence": round(confidence, 4)}


if __name__ == "__main__":
    import sys
    print(predict_image(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "../models/product_classifier.pt"))
