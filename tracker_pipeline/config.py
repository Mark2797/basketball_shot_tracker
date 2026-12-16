"""Fixed production settings for the two supported gym views."""
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"
MViT_FILE = "mvit_v2_s-ae3be167.pth"
MODEL_HASHES = {
    "basketball_yolov8.pt": "72c1e7c64cc6054db3dc5429385630f81c2136f5935fed546e6887bfe158d306",
    "yolo11m-pose.pt": "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2",
    "yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    MViT_FILE: "ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975",
}


def camera_profile(stem):
    return "camera_2" if stem.endswith("-2") else "camera_1"
