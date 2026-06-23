import argparse
import queue
import re
import subprocess
import threading
import time
import warnings
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL.*")

import cv2
from ultralytics import YOLO

try:
    import speech_recognition as sr
except ImportError:  # Voice commands can still be typed in the terminal.
    sr = None


AMOUNT_WORDS = (
    "how much",
    "money",
    "total",
    "count",
    "worth",
    "amount",
    "كام",
    "كم",
    "فلوس",
    "معايا",
    "معي",
    "عندي",
    "المبلغ",
    "الاجمالي",
    "الإجمالي",
    "النقود",
)
IDENTIFY_WORDS = (
    "what",
    "banknote",
    "note",
    "currency",
    "bill",
    "detect",
    "identify",
    "ايه",
    "إيه",
    "ما هي",
    "ما هذا",
    "الورقة",
    "ورقة",
    "بنكنوت",
    "العملة",
    "الفئة",
    "نوع",
)
QUIT_WORDS = ("quit", "exit", "stop app", "close", "خروج", "اقفل", "اغلق", "وقف", "انهاء", "إنهاء")
NO_BANKNOTE_LABELS = {"none", "no_banknote", "background", "empty"}
DEFAULT_ARABIC_VOICE = "default"
DEFAULT_VOICE_ALIASES = {"", "default", "system", "system-default", "macos-default"}
SAY_VOICE: Optional[str] = None
ARABIC_AMOUNTS = {
    1: "جنيه واحد",
    5: "خمسة جنيه",
    10: "عشرة جنيه",
    20: "عشرين جنيه",
    50: "خمسين جنيه",
    100: "مئة جنيه",
    200: "مئتين جنيه",
}


@dataclass
class Prediction:
    label: str
    confidence: float
    margin: float
    amount: Optional[int]


def say(text: str) -> None:
    try:
        command = ["say", text] if SAY_VOICE is None else ["say", "-v", SAY_VOICE, text]
        subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def listed_voice_name(line: str) -> Optional[str]:
    match = re.match(r"^(.+?)\s{2,}[a-z]{2}[_-]", line)
    if match:
        return match.group(1).strip()
    return None


def resolve_voice(voice: Optional[str]) -> Optional[str]:
    if voice is None or voice.strip().lower() in DEFAULT_VOICE_ALIASES:
        return None

    try:
        voices = subprocess.run(
            ["say", "-v", "?"],
            check=False,
            text=True,
            capture_output=True,
        ).stdout
    except Exception:
        return voice

    available = {
        name
        for line in voices.splitlines()
        if (name := listed_voice_name(line))
    }
    available_by_lower = {name.lower(): name for name in available}
    requested = voice.strip()
    requested_lower = requested.lower()

    if requested in available:
        return requested
    if requested_lower in available_by_lower:
        return available_by_lower[requested_lower]
    if requested_lower in {"tarik", "tarek"} and "Tarik (Enhanced)" in available:
        return "Tarik (Enhanced)"
    if requested_lower in {"maged", "majed"} and "Majed" in available:
        return "Majed"
    return requested


def safe_command_for_log(command: str) -> str:
    return command if command.isascii() else "[voice command]"


def normalize_command(command: str) -> str:
    return re.sub(r"\s+", " ", command.lower()).strip()


def command_intent(command: str) -> str:
    command = normalize_command(command)
    if any(word in command for word in QUIT_WORDS):
        return "quit"
    if any(word in command for word in AMOUNT_WORDS):
        return "amount"
    if any(word in command for word in IDENTIFY_WORDS):
        return "identify"
    return "unknown"


def clean_label(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip()


def amount_from_label(label: str) -> Optional[int]:
    match = re.search(r"\d+", label)
    if not match:
        return None
    return int(match.group(0))


def format_banknote(label: str) -> str:
    label = clean_label(label)
    amount = amount_from_label(label)
    if amount is None:
        return label
    return amount_to_phrase(amount)


def amount_to_phrase(amount: int) -> str:
    return ARABIC_AMOUNTS.get(amount, f"{amount} جنيه")


def accepted_classification(result, conf: float, min_margin: float) -> Optional[Prediction]:
    if result.probs is None:
        return None

    scores = result.probs.data.detach().cpu().tolist()
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    top_index, top_conf = ranked[0]
    next_conf = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(top_conf - next_conf)
    label = result.names[top_index]

    if label.lower() in NO_BANKNOTE_LABELS:
        return None
    if float(top_conf) < conf or margin < min_margin:
        return None
    return Prediction(
        label=label,
        confidence=float(top_conf),
        margin=margin,
        amount=amount_from_label(label),
    )


def detector_evidence_score(confidences: list[float]) -> float:
    if not confidences:
        return 0.0

    ranked = sorted(confidences, reverse=True)
    return min(1.0, ranked[0] + 0.75 * sum(ranked[1:]))


def predictions_from_boxes(
    result,
    conf: float,
    min_margin: float,
) -> tuple[Optional[Prediction], Optional[Prediction]]:
    if result.boxes is None or len(result.boxes) == 0:
        return None, None

    grouped: dict[int, list[tuple[float, str]]] = {}
    for box in result.boxes:
        confidence = float(box.conf[0])
        label = result.names[int(box.cls[0])]
        if label.lower() in NO_BANKNOTE_LABELS:
            continue
        amount = amount_from_label(label)
        if amount is None:
            continue
        grouped.setdefault(amount, []).append((confidence, label))
    if not grouped:
        return None, None

    ranked_groups = []
    for amount, detections in grouped.items():
        detections = sorted(detections, reverse=True)
        best_confidence, best_label = detections[0]
        evidence = detector_evidence_score([confidence for confidence, _ in detections])
        ranked_groups.append((evidence, best_confidence, best_label, amount))

    ranked_groups.sort(reverse=True)
    top_evidence, top_confidence, top_label, top_amount = ranked_groups[0]
    next_evidence = ranked_groups[1][0] if len(ranked_groups) > 1 else 0.0
    margin = 1.0 if len(ranked_groups) == 1 else float(top_evidence - next_evidence)
    raw_prediction = Prediction(
        label=top_label,
        confidence=float(top_confidence),
        margin=margin,
        amount=top_amount,
    )
    if raw_prediction.confidence < conf or raw_prediction.margin < min_margin:
        return raw_prediction, None
    return raw_prediction, raw_prediction


def classify_frame(model: YOLO, frame, imgsz: int, conf: float, min_margin: float):
    results = model.predict(frame, imgsz=imgsz, conf=min(conf, 0.05), verbose=False)
    if not results:
        return None, None

    result = results[0]
    if result.probs is None:
        return predictions_from_boxes(result, conf=conf, min_margin=min_margin)

    scores = result.probs.data.detach().cpu().tolist()
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    top_index, top_conf = ranked[0]
    next_conf = ranked[1][1] if len(ranked) > 1 else 0.0
    label = result.names[top_index]
    margin = float(top_conf - next_conf)
    raw_prediction = Prediction(
        label=label,
        confidence=float(top_conf),
        margin=margin,
        amount=amount_from_label(label),
    )
    accepted = accepted_classification(result, conf=conf, min_margin=min_margin)
    return raw_prediction, accepted


def display_label(label: str) -> str:
    amount = amount_from_label(label)
    if amount is None:
        return clean_label(label)
    return f"{amount} EGP"


def safe_capture_label(label: str) -> str:
    amount = amount_from_label(label)
    if amount is not None:
        return str(amount)
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", label).strip("_").lower()
    return normalized or "unknown"


def prediction_is_speech_ready(
    prediction: Optional[Prediction],
    speech_conf: float,
    speech_min_margin: float,
) -> bool:
    return (
        prediction is not None
        and prediction.confidence >= speech_conf
        and prediction.margin >= speech_min_margin
    )


def draw_prediction_overlay(
    frame,
    raw_prediction: Optional[Prediction],
    accepted: Optional[Prediction],
    speech_conf: float,
    speech_min_margin: float,
) -> None:
    if raw_prediction is None:
        text = "No prediction"
        color = (120, 180, 255)
    elif raw_prediction.label.lower() in NO_BANKNOTE_LABELS:
        text = f"No banknote detected: {raw_prediction.confidence:.2f} margin {raw_prediction.margin:.2f}"
        color = (120, 180, 255)
    elif not prediction_is_speech_ready(accepted, speech_conf, speech_min_margin):
        text = (
            f"Uncertain banknote: "
            f"{raw_prediction.confidence:.2f} margin {raw_prediction.margin:.2f}"
        )
        color = (0, 215, 255)
    else:
        text = f"{display_label(accepted.label)}: {accepted.confidence:.2f} margin {accepted.margin:.2f}"
        color = (0, 255, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    thickness = 2
    (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(10, frame.shape[1] - text_width - 14)
    y = 34 + text_height // 2
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def speak_prediction(intent: str, predictions: list[Prediction]) -> None:
    if not predictions:
        say("لا أرى ورقة نقدية بوضوح. قرّب العملة من الكاميرا.")
        return

    if len(predictions) == 1:
        prediction = predictions[0]
        banknote = format_banknote(prediction.label)
        if intent == "amount" and prediction.amount is not None:
            say(banknote)
        else:
            say(banknote)
        return

    detected = [format_banknote(prediction.label) for prediction in predictions]
    amounts = [prediction.amount for prediction in predictions if prediction.amount is not None]
    if intent == "amount" and amounts:
        say(f"أرى {', '.join(detected)}. المبلغ الظاهر {amount_to_phrase(sum(amounts))}.")
    else:
        say(f"أرى {', '.join(detected)}.")


def resolve_model_path(model_arg: Optional[Path]) -> Path:
    if model_arg is not None:
        return model_arg.expanduser()

    candidates = (
        Path("runs/detect/currency-detector-combined-n320-cpu-full/weights/best.pt"),
        Path("runs/classify/currency-denomination-none-partial-n224/weights/best.pt"),
        Path("runs/classify/currency-denomination-none-n224/weights/best.pt"),
        Path("runs/classify/currency-denomination-n224-baseline/weights/best.pt"),
        Path("runs/classify/currency-denomination/weights/best.pt"),
        Path("runs/classify/currency/weights/best.pt"),
        Path("runs/classify/train/weights/best.pt"),
        Path("best.pt"),
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No trained currency model was found. Train first with train_currency.py, "
        "or pass --model /path/to/best.pt."
    )


def predict_frame(model: YOLO, frame, imgsz: int, conf: float, min_margin: float) -> list[Prediction]:
    results = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)
    if not results:
        return []

    result = results[0]
    classification = accepted_classification(result, conf=conf, min_margin=min_margin)
    if classification is not None:
        return [classification]

    raw_prediction, accepted = predictions_from_boxes(
        result,
        conf=conf,
        min_margin=min_margin,
    )
    if accepted is None:
        return []
    return [accepted]


def stable_predict(
    model: YOLO,
    frame_source,
    imgsz: int,
    conf: float,
    min_margin: float,
    samples: int,
    sample_delay: float,
    required_vote_ratio: float,
) -> list[Prediction]:
    votes: Counter[str] = Counter()
    best_by_label: dict[str, Prediction] = {}

    for _ in range(samples):
        frame = frame_source()
        if frame is None:
            time.sleep(sample_delay)
            continue

        for prediction in predict_frame(
            model,
            frame,
            imgsz=imgsz,
            conf=conf,
            min_margin=min_margin,
        ):
            votes[prediction.label] += 1
            current_best = best_by_label.get(prediction.label)
            if current_best is None or prediction.confidence > current_best.confidence:
                best_by_label[prediction.label] = prediction

        time.sleep(sample_delay)

    if not votes:
        return []

    required_votes = max(3, int(round(samples * required_vote_ratio)))
    stable_labels = [label for label, count in votes.items() if count >= required_votes]
    if stable_labels:
        return [best_by_label[label] for label in stable_labels]

    return []


def microphone_listener(commands: queue.Queue[str], stop_event: threading.Event, language: str) -> None:
    if sr is None:
        return

    recognizer = sr.Recognizer()
    try:
        microphone = sr.Microphone()
    except Exception as exc:
        say(f"الميكروفون غير متاح. يمكنك كتابة الأوامر في التيرمينال.")
        return

    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.7)

    say("المساعد جاهز.")
    while not stop_event.is_set():
        try:
            with microphone as source:
                audio = recognizer.listen(source, timeout=1, phrase_time_limit=5)
            command = recognizer.recognize_google(audio, language=language)
            print(f"Heard: {safe_command_for_log(command)}")
            commands.put(command)
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            continue
        except Exception as exc:
            print(f"Voice recognition error: {exc}")
            time.sleep(1)


def typed_listener(commands: queue.Queue[str], stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            command = input("> ")
        except EOFError:
            return
        if command.strip():
            commands.put(command)


def draw_status(frame, status: str) -> None:
    if not status:
        return
    cv2.putText(
        frame,
        status,
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatic Arabic currency camera speaker")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to trained YOLO currency model. Defaults to the best available local model.",
    )
    parser.add_argument("--source", type=int, default=0, help="Camera index")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.55, help="Confidence threshold")
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.0,
        help="Required gap between the top prediction and runner-up",
    )
    parser.add_argument("--samples", type=int, default=7, help="Frames to sample per command")
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=2,
        help="Consecutive accepted frames required before automatic Arabic announcement",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.8,
        help="Seconds between automatic Arabic announcements",
    )
    parser.add_argument("--warmup", type=float, default=0.3, help="Silent startup seconds")
    parser.add_argument(
        "--speech-conf",
        type=float,
        default=0.70,
        help="Confidence required before speaking a prediction",
    )
    parser.add_argument(
        "--speech-min-margin",
        type=float,
        default=0.0,
        help="Top-vs-runner-up margin required before speaking a prediction",
    )
    parser.add_argument(
        "--vote-window",
        type=int,
        default=3,
        help="Recent accepted predictions used for spoken-label voting",
    )
    parser.add_argument(
        "--vote-min-count",
        type=int,
        default=2,
        help="Minimum matching predictions inside --vote-window before speech",
    )
    parser.add_argument(
        "--reset-frames",
        type=int,
        default=6,
        help="No-banknote frames required before allowing a new spoken denomination.",
    )
    parser.add_argument(
        "--repeat-same",
        action="store_true",
        help="Repeat the same denomination after cooldown while the same banknote remains visible.",
    )
    parser.add_argument(
        "--capture-label",
        type=str,
        default=None,
        help="Save raw camera frames for retraining under assets/hard_cases/<label>.",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=Path("assets/hard_cases"),
        help="Root folder for hard-case camera captures.",
    )
    parser.add_argument(
        "--capture-every",
        type=int,
        default=6,
        help="Save one retraining frame every N camera frames when --capture-label is set.",
    )
    parser.add_argument(
        "--capture-limit",
        type=int,
        default=120,
        help="Maximum hard-case frames to save; use 0 for no limit.",
    )
    parser.add_argument(
        "--required-vote-ratio",
        type=float,
        default=0.65,
        help="Share of sampled frames that must agree before speaking a prediction",
    )
    parser.add_argument(
        "--sample-delay",
        type=float,
        default=0.08,
        help="Seconds between sampled frames",
    )
    parser.add_argument(
        "--typed-only",
        action="store_true",
        help="Type commands in the terminal instead of automatic detection.",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Listen for voice commands instead of automatic detection.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=DEFAULT_ARABIC_VOICE,
        help="macOS voice used for Arabic announcements. Use default for the system voice.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en-US",
        help="Speech-recognition language code for voice commands",
    )
    parser.add_argument(
        "--show-status",
        action="store_true",
        help="Draw small English status text on the camera window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global SAY_VOICE
    SAY_VOICE = resolve_voice(args.voice)
    model_path = resolve_model_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.source}")

    commands: queue.Queue[str] = queue.Queue()
    stop_event = threading.Event()
    latest_frame = None
    frame_lock = threading.Lock()
    status = ""
    automatic_mode = not args.typed_only and not args.listen

    def get_latest_frame():
        with frame_lock:
            return None if latest_frame is None else latest_frame.copy()

    listeners: list[threading.Thread] = []
    if args.typed_only:
        listeners.append(
            threading.Thread(target=typed_listener, args=(commands, stop_event), daemon=True)
        )
    elif args.listen and sr is None:
        raise RuntimeError(
            "SpeechRecognition is not installed. Run without --listen for automatic Arabic detection, "
            "or install microphone dependencies later."
        )
    elif args.listen:
        listeners.append(
            threading.Thread(
                target=microphone_listener,
                args=(commands, stop_event, args.language),
                daemon=True,
            )
        )
    for listener in listeners:
        listener.start()

    if args.typed_only:
        say("الكاميرا جاهزة. اكتب سؤالا مثل: معايا كام فلوس؟")

    recent_labels = deque(maxlen=max(1, args.vote_window))
    no_banknote_frames = 0
    spoken_label = None
    last_spoken_at = 0.0
    started_at = time.time()
    frame_index = 0
    capture_count = 0
    capture_root = None
    capture_label = None
    if args.capture_label:
        capture_label = safe_capture_label(args.capture_label)
        capture_root = (
            args.capture_dir
            if args.capture_dir.is_absolute()
            else Path(__file__).resolve().parent / args.capture_dir
        )
        capture_root = capture_root / capture_label
        capture_root.mkdir(parents=True, exist_ok=True)
        print(f"Saving hard-case frames to: {capture_root}")

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            with frame_lock:
                latest_frame = frame.copy()

            if (
                capture_root is not None
                and args.capture_every > 0
                and frame_index % args.capture_every == 0
                and (args.capture_limit <= 0 or capture_count < args.capture_limit)
            ):
                stamp = time.strftime("%Y%m%d-%H%M%S")
                destination = capture_root / f"{capture_label}-{stamp}-{capture_count:04d}.jpg"
                cv2.imwrite(str(destination), frame)
                capture_count += 1

            if automatic_mode:
                raw_prediction, prediction = classify_frame(
                    model=model,
                    frame=frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    min_margin=args.min_margin,
                )
                draw_prediction_overlay(
                    frame,
                    raw_prediction,
                    prediction,
                    speech_conf=args.speech_conf,
                    speech_min_margin=args.speech_min_margin,
                )
                no_banknote_visible = (
                    raw_prediction is None
                    or raw_prediction.label.lower() in NO_BANKNOTE_LABELS
                    or (
                        prediction is None
                        and raw_prediction.confidence < args.conf
                    )
                )
                if no_banknote_visible:
                    recent_labels.clear()
                    no_banknote_frames += 1
                    if no_banknote_frames >= args.reset_frames:
                        spoken_label = None
                elif prediction is None:
                    recent_labels.clear()
                    no_banknote_frames = 0
                else:
                    no_banknote_frames = 0
                    if prediction_is_speech_ready(
                        prediction,
                        speech_conf=args.speech_conf,
                        speech_min_margin=args.speech_min_margin,
                    ):
                        recent_labels.append(prediction.label)
                    else:
                        recent_labels.clear()

                    now = time.time()
                    if recent_labels:
                        label, vote_count = Counter(recent_labels).most_common(1)[0]
                        required_votes = max(1, args.vote_min_count, args.stable_frames)
                        enough_votes = len(recent_labels) >= required_votes and vote_count >= required_votes
                        enough_time = (now - started_at) > args.warmup
                        cooldown_done = (now - last_spoken_at) > args.cooldown
                        can_speak_label = (
                            spoken_label is None
                            or (args.repeat_same and spoken_label == label)
                        )
                        if enough_time and cooldown_done and enough_votes and can_speak_label:
                            say(format_banknote(label))
                            spoken_label = label
                            last_spoken_at = now

            while not commands.empty():
                command = commands.get()
                intent = command_intent(command)
                if intent == "quit":
                    stop_event.set()
                    break
                if intent == "unknown":
                    say("من فضلك اسأل عن المبلغ أو فئة الورقة النقدية.")
                    continue

                status = "Detecting..." if args.show_status else ""
                predictions = stable_predict(
                    model=model,
                    frame_source=get_latest_frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    min_margin=args.min_margin,
                    samples=args.samples,
                    sample_delay=args.sample_delay,
                    required_vote_ratio=args.required_vote_ratio,
                )
                speak_prediction(intent, predictions)
                status = "Ready for next command" if args.show_status else ""

            if args.show_status:
                draw_status(frame, status)
            cv2.imshow("Currency voice assistant", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
