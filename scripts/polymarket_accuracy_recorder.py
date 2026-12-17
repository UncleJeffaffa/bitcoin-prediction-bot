
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_FILE = os.path.join(BASE_DIR, "polymarket_accuracy.json")

COINBASE_URL = "https://api.exchange.coinbase.com"
GAMMA_URL = "https://gamma-api.polymarket.com"

USER_AGENT = "BTC15MinuteAccuracyRecorder/1.0"


def get_json(url):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT}
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return {"predictions": []}

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return {"predictions": []}

        if not isinstance(data.get("predictions"), list):
            data["predictions"] = []

        return data

    except (json.JSONDecodeError, OSError):
        return {"predictions": []}


def save_history(history):
    temporary_file = HISTORY_FILE + ".tmp"

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    os.replace(temporary_file, HISTORY_FILE)


def get_candles():
    end_time = int(time.time())
    start_time = end_time - (120 * 60)

    url = (
        f"{COINBASE_URL}/products/BTC-USD/candles"
        f"?granularity=60&start={start_time}&end={end_time}"
    )

    rows = get_json(url)

    candles = []

    for row in rows:
        if len(row) < 5:
            continue

        candles.append({
            "time": int(row[0]),
            "low": float(row[1]),
            "high": float(row[2]),
            "open": float(row[3]),
            "close": float(row[4])
        })

    candles.sort(key=lambda candle: candle["time"])

    current_minute = int(time.time()) // 60 * 60

    candles = [
        candle for candle in candles
        if candle["time"] < current_minute
    ]

    return candles[-60:]


def ema(values, period):
    if not values:
        return None

    multiplier = 2 / (period + 1)
    result = values[0]

    for value in values[1:]:
        result = (
            value * multiplier
            + result * (1 - multiplier)
        )

    return result


def rsi(values, period=14):
    if len(values) <= period:
        return None

    gains = []
    losses = []

    for index in range(len(values) - period, len(values)):
        change = values[index] - values[index - 1]
        gains.append(max(change, 0))
        losses.append(max(-change, 0))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    if average_loss == 0:
        return 100

    relative_strength = average_gain / average_loss

    return 100 - (100 / (1 + relative_strength))


def calculate_signal(candles):
    if len(candles) < 25:
        raise RuntimeError(
            "Not enough completed Coinbase candles."
        )

    closes = [candle["close"] for candle in candles]

    fast_ema = ema(closes, 9)
    slow_ema = ema(closes, 21)
    current_rsi = rsi(closes, 14)

    momentum = (
        (closes[-1] / closes[-16]) - 1
    ) * 100

    green = closes[-1] > closes[-2]

    score = 0

    if fast_ema > slow_ema:
        score += 1
    elif fast_ema < slow_ema:
        score -= 1

    if momentum > 0.025:
        score += 1
    elif momentum < -0.025:
        score -= 1

    if current_rsi is not None:
        if current_rsi > 55:
            score += 1
        elif current_rsi < 45:
            score -= 1

    if green:
        score += 0.25
    else:
        score -= 0.25

    if score >= 1:
        direction = "UP"
    elif score <= -1:
        direction = "DOWN"
    else:
        direction = "WAIT"

    return direction, round(score, 2)


def current_market_slug():
    now = int(time.time())
    market_start = (now // 900) * 900

    slug = f"btc-updown-15m-{market_start}"

    return slug, market_start


def get_market(slug):
    url = f"{GAMMA_URL}/markets/slug/{slug}"
    return get_json(url)


def get_market_outcome(market):
    outcomes = market.get("outcomes")
    prices = market.get("outcomePrices")

    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)

    if isinstance(prices, str):
        prices = json.loads(prices)

    if not isinstance(outcomes, list):
        return None

    if not isinstance(prices, list):
        return None

    for outcome, price in zip(outcomes, prices):
        try:
            price = float(price)
        except (TypeError, ValueError):
            continue

        if price >= 0.99:
            name = str(outcome).strip().upper()

            if name in ("UP", "DOWN"):
                return name

    return None


def grade_predictions(history):
    changed = False
    now = int(time.time())

    for prediction in history["predictions"]:
        if prediction.get("correct") is not None:
            continue

        market_start = prediction.get("market_start")

        if not isinstance(market_start, (int, float)):
            continue

        if now < market_start + 930:
            continue

        slug = prediction.get("slug")

        if not slug:
            continue

        try:
            market = get_market(slug)
            outcome = get_market_outcome(market)

        except Exception as error:
            print(
                f"Could not check settlement for {slug}: {error}"
            )
            continue

        if outcome:
            prediction["outcome"] = outcome

            prediction["correct"] = (
                prediction.get("prediction") == outcome
            )

            prediction["evaluated_at"] = datetime.now(
                timezone.utc
            ).isoformat()

            changed = True

            print(
                f"Settled {slug}: "
                f"prediction={prediction.get('prediction')}, "
                f"outcome={outcome}, "
                f"correct={prediction['correct']}"
            )

    return changed


def main():
    history = load_history()

    # Grade previously recorded predictions.
    if grade_predictions(history):
        print("Older predictions were graded.")

    slug, market_start = current_market_slug()

    already_recorded = any(
        item.get("slug") == slug
        for item in history["predictions"]
    )

    if not already_recorded:
        try:
            candles = get_candles()

            direction, score = calculate_signal(candles)

            if direction in ("UP", "DOWN"):
                market = get_market(slug)

                if not market.get("closed", False):
                    prediction = {
                        "slug": slug,
                        "market_start": market_start,
                        "recorded_at": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "prediction": direction,
                        "score": score,
                        "outcome": None,
                        "correct": None,
                        "evaluated_at": None
                    }

                    history["predictions"].append(prediction)

                    print(
                        f"Recorded {direction} for {slug}; "
                        f"score={score}"
                    )

                else:
                    print(f"Market already closed: {slug}")

            else:
                print(
                    f"Signal is WAIT for {slug}; "
                    "not recording a prediction."
                )

        except Exception as error:
            print(
                f"Could not record current market: {error}"
            )

    else:
        print(
            f"Already recorded this market: {slug}"
        )

    # Always save the JSON file, even when the signal is WAIT.
    save_history(history)

    print("Accuracy history saved.")

    total = len(history["predictions"])

    settled = [
        item for item in history["predictions"]
        if item.get("correct") is not None
    ]

    correct = sum(
        1 for item in settled
        if item.get("correct") is True
    )

    accuracy = (
        round(correct / len(settled) * 100, 1)
        if settled else 0
    )

    print(
        f"Total: {total} | "
        f"Settled: {len(settled)} | "
        f"Correct: {correct} | "
        f"Accuracy: {accuracy}%"
    )


if __name__ == "__main__":
    main()
