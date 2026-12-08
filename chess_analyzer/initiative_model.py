"""Pure-Python inference from the offline initiative weights."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from .initiative_features import FEATURE_NAMES, extract_features


MODEL_PATH = Path(__file__).with_name("study_data") / "initiative_model.json"
_SETUP = (1.1, .7, .14, .9, 1.6, 1.3, .9, 1.5, 1.2, 1.0, .34, .2, .8, .65, .9, .65, 1.0, 3.2, 2.8, 1.2)
_STRIKE = (1.2, .25, .10, .8, .55, .4, .45, .6, .6, .25, .30, 2.6, 2.5, .8, 1.0, 1.55, .8, 2.8, 2.6, .9)
_REASONS = (
    "فشار سوارها روی خانه‌های اطراف شاه بیشتر می‌شود",
    "سوارها برای حمله به شاه نزدیک‌تر می‌شوند",
    "مهره به شاه حریف نزدیک‌تر می‌شود",
    "فضای فرار یا امکان قلعهٔ شاه حریف محدود می‌شود",
    "رخ یا وزیر در ستون باز یا نیمه‌باز نزدیک شاه فعال می‌شود",
    "سوارهای سنگین و فیل از یک خط به سمت حریف فشار می‌آورند",
    "پیشروی پیاده به سپر شاه حریف فشار می‌آورد",
    "اهرم پیاده‌ای زمینهٔ گشودن خط حمله را فراهم می‌کند",
    "سوار خانه‌ای را اشغال یا کنترل می‌کند که پیادهٔ حریف به‌راحتی آن را نمی‌راند",
    "مهرهٔ کم‌تحرک فعال می‌شود یا رخ‌ها به هم وصل می‌شوند",
    "درگیری میان مهره‌ها بیشتر می‌شود",
    "حریف امکان گرفتن ماده را دارد و کسب جبران نیاز به محاسبه دارد",
    "پیشنهاد کیفیت با فشار روی شاه یا پایگاه سوار همراه است",
    "یکی از مدافعان اصلی شاه یا مرکز زیر فشار می‌رود",
    "خط میخکوبی یا اشعهٔ ایکس روی شاه یا وزیر ایجاد می‌شود",
    "کیش تعداد پاسخ‌های حریف را محدود می‌کند",
    "پاسخ موتور شاه یا یکی از مدافعانش را جابه‌جا می‌کند",
    "", "",
    "تهدیدهای فعال شانس ضدحمله را حفظ می‌کنند",
)


@dataclass(frozen=True, slots=True)
class _Weights:
    mean: tuple
    std: tuple
    setup: tuple
    strike: tuple


def _vector(data, key):
    values = tuple(float(value) for value in data[key])
    if len(values) != len(FEATURE_NAMES) or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Invalid initiative model vector: {key}")
    return values


@lru_cache(maxsize=1)
def _weights():
    try:
        with MODEL_PATH.open(encoding="utf-8") as file:
            data = json.load(file)
        if tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Invalid initiative model features")
        std = _vector(data, "std")
        if min(std) <= 0:
            raise ValueError("Invalid initiative model scales")
        return _Weights(_vector(data, "mean"), std, _vector(data, "setup_weights"), _vector(data, "strike_weights"))
    except (OSError, KeyError, TypeError, ValueError):
        return _Weights((0.,) * len(FEATURE_NAMES), (1.,) * len(FEATURE_NAMES), _SETUP, _STRIKE)


def initiative_scores(features, *, explain=False):
    weights = _weights()
    raw = tuple(features[name] for name in FEATURE_NAMES)
    scaled = tuple((value - mean) / std for value, mean, std in zip(raw, weights.mean, weights.std, strict=True))
    setup = sum(weight * value for weight, value in zip(weights.setup, scaled, strict=True))
    strike = sum(weight * value for weight, value in zip(weights.strike, scaled, strict=True))
    reason = ""
    if explain:
        contributions = []
        for name, weight, value, std, text in zip(FEATURE_NAMES, weights.setup, raw, weights.std, _REASONS, strict=True):
            if weight > 0 and value > 0 and text:
                if name == "counterplay_when_behind" and value == .5:
                    text = "با حفظ وزیرها امکان ضدحمله باقی می‌ماند"
                contributions.append((weight * value / std, text))
        reason = " و ".join(text for _, text in sorted(contributions, reverse=True)[:2])
        if reason:
            reason += "."
    return setup, strike, reason


def score_setup(board, move, reply=None, *, anchor_cp=0) -> tuple[float, str]:
    setup, _, reason = initiative_scores(extract_features(board, move, reply, anchor_cp=anchor_cp), explain=True)
    return setup, reason


def score_strike(board, move, *, anchor_cp=0) -> float:
    _, strike, _ = initiative_scores(extract_features(board, move, anchor_cp=anchor_cp))
    return strike
