import argparse
import re
import subprocess
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


MODEL_CANDIDATES = (
    Path("runs/classify/currency-denomination-none-partial-n224/weights/best.pt"),
    Path("runs/classify/currency-denomination-none-n224/weights/best.pt"),
    Path("runs/classify/currency-denomination-n224-baseline/weights/best.pt"),
    Path("runs/classify/currency-denomination/weights/best.pt"),
    Path("runs/classify/currency/weights/best.pt"),
    Path("runs/classify/train/weights/best.pt"),
    Path("best.pt"),
)
NO_BANKNOTE_LABELS = {"none", "no_banknote", "background", "empty"}
DEFAULT_ARABIC_VOICE = "Majed"
ARABIC_AMOUNTS = {
    1: "جنيه مصري واحد",
    5: "خمسة جنيه مصري",
    10: "عشرة جنيه مصري",
    20: "عشرين جنيه مصري",
    50: "خمسين جنيه مصري",
    100: "مئة جنيه مصري",
    200: "مئتين جنيه مصري",
}


def say(text: str, voice: str) -> None:
    """
    Speak text on macOS using the built-in 'say' command.
    Fails silently if the command is unavailable.
    """
    try:
        subprocess.Popen(
            ["say", "-v", resolve_voice(voice), text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def resolve_voice(voice: str) -> str:
    try:
        voices = subprocess.run(
            ["say", "-v", "?"],
            check=False,
            text=True,
            capture_output=True,
        ).stdout
    except Exception:
        return voice

    available = {line.split()[0] for line in voices.splitlines() if line.strip()}
    if voice in available:
        return voice
    if voice.lower() == "maged" and "Majed" in available:
        return "Majed"
    if "Majed" in available:
        return "Majed"
    return voice


def resolve_model_path(model_path: Path) -> Path:
    if model_path.exists():
        return model_path
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Model not found at {model_path}. Train first or pass --model /path/to/best.pt."
    )


def label_to_phrase(label: str) -> str:
    amount_match = re.search(r"\d+", label)
    if not amount_match:
        return label.replace("_", " ").replace("-", " ")
    amount = int(amount_match.group(0))
    return ARABIC_AMOUNTS.get(amount, f"{amount} جنيه مصري")


def label_to_display(label: str) -> str:
    amount_match = re.search(r"\d+", label)
    if not amount_match:
        return label.replace("_", " ").replace("-", " ")
    return f"{amount_match.group(0)} EGP"


def accepted_prediction(result, conf_threshold: float, min_margin: float):
    probs = result.probs
    if probs is None:
        return None

    scores = probs.data.detach().cpu().tolist()
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    top_index, top_conf = ranked[0]
    next_conf = ranked[1][1] if len(ranked) > 1 else 0.0
    label = result.names[top_index]
    margin = float(top_conf - next_conf)

    if label.lower() in NO_BANKNOTE_LABELS:
        return None
    if float(top_conf) < conf_threshold or margin < min_margin:
        return None
    return label, float(top_conf), margin


def main():
    parser = argparse.ArgumentParser(description="Realtime currency classifier")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/classify/currency-denomination-none-partial-n224/weights/best.pt"),
        help="Path to trained YOLO classification model",
    )
    parser.add_argument("--source", type=int, default=0, help="Camera index")
    parser.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    parser.add_argument(
        "--conf", type=float, default=0.96, help="Confidence threshold for accepted predictions"
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.65,
        help="Required gap between the top prediction and runner-up",
    )
    parser.add_argument(
        "--cooldown", type=float, default=4.0, help="Seconds between announcements"
    )
    parser.add_argument(
        "--stable_frames",
        type=int,
        default=12,
        help="Require this many consecutive frames for the same class",
    )
    parser.add_argument("--warmup", type=float, default=2.0, help="Silent startup seconds")
    parser.add_argument(
        "--auto-speak",
        action="store_true",
        help="Speak stable predictions automatically. Disabled by default to prevent accidental guesses.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=DEFAULT_ARABIC_VOICE,
        help="macOS voice used for Arabic announcements",
    )
    args = parser.parse_args()

    args.model = resolve_model_path(args.model)

    model = YOLO(str(args.model))
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.source}")

    last_label = None
    stable_count = 0
    last_spoken_at = 0.0
    started_at = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(
                frame, imgsz=args.imgsz, conf=args.conf, verbose=False
            )
            if not results:
                cv2.imshow("Currency", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            prediction = accepted_prediction(
                results[0],
                conf_threshold=args.conf,
                min_margin=args.min_margin,
            )
            if prediction is None:
                last_label = None
                stable_count = 0
                cv2.putText(
                    frame,
                    "No banknote detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (120, 180, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Currency", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            label, conf, margin = prediction

            if label == last_label:
                stable_count += 1
            else:
                last_label = label
                stable_count = 1

            now = time.time()
            should_speak = (
                args.auto_speak
                and (now - started_at) > args.warmup
                and stable_count >= args.stable_frames
                and (now - last_spoken_at) > args.cooldown
            )
            if should_speak:
                say(label_to_phrase(label), voice=args.voice)
                last_spoken_at = now

            # Overlay label for visual debugging.
            display_label = label_to_display(label)
            cv2.putText(
                frame,
                f"{display_label}: {conf:.2f} margin {margin:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Currency", frame)

            # Exit on Esc key.
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

