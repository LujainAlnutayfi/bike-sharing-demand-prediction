"""Local web demo for the project's final Random Forest model."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.utils import ROOT, RESULTS, SEED, load_split, pipeline, xy

WEB = ROOT / "web"
PRESET_TIMES = {
    "rush": "2012-08-08 17:00:00",
    "night": "2012-08-08 02:00:00",
    "weekend": "2012-08-11 13:00:00",
}
CATEGORIES = {
    "yr": (0, 1), "mnth": (1, 12), "hr": (0, 23), "season": (1, 4),
    "weekday": (0, 6), "holiday": (0, 1), "weathersit": (1, 4),
}
WEATHER = ("temp", "atemp", "hum", "windspeed")


def build_application():
    train, test = load_split()
    features, target = xy(train)
    summary = json.loads((RESULTS / "final_metrics.json").read_text())
    model = pipeline(RandomForestRegressor(random_state=SEED, n_jobs=1), kind="tree")
    model.set_params(**summary["best_params"])
    model.fit(features, target)

    indexed = test.set_index("timestamp")
    presets = {}
    for name, timestamp in PRESET_TIMES.items():
        row = indexed.loc[pd.Timestamp(timestamp)]
        presets[name] = {
            "timestamp": timestamp,
            "actual": int(row["cnt"]),
            "inputs": {
                **{key: int(row[key]) for key in CATEGORIES},
                **{key: float(row[key]) for key in WEATHER},
            },
        }
    comparison = pd.read_csv(RESULTS / "all_model_results.csv")
    overview = {
        "summary": summary,
        "presets": presets,
        "comparison": comparison[["Model", "val_RMSE_mean", "val_RMSE_std"]].to_dict("records"),
    }
    return model, overview


def predict(model, inputs):
    if not isinstance(inputs, dict):
        raise ValueError("Enter a valid scenario.")
    row = {}
    for key, (low, high) in CATEGORIES.items():
        value = inputs.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid value for {key}.")
        row[key] = value
    for key in WEATHER:
        value = inputs.get(key)
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"Enter a value between 0 and 1 for {key}.")
        row[key] = value
    row["workingday"] = int(row["weekday"] not in (0, 6) and row["holiday"] == 0)
    hours = pd.DataFrame([{**row, "hr": hour} for hour in range(24)])
    hourly = model.predict(hours).round(2).tolist()
    return {"prediction": hourly[row["hr"]], "hourly": hourly, "workingday": bool(row["workingday"])}


def serve(port):
    print("Training the final Random Forest on the original training split…", flush=True)
    model, overview = build_application()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, payload):
            self.send_bytes(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            if self.path == "/api/overview":
                self.send_json(200, overview)
                return
            assets = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            }
            if self.path not in assets:
                self.send_error(404)
                return
            name, content_type = assets[self.path]
            self.send_bytes(200, (WEB / name).read_bytes(), content_type)

        def do_POST(self):
            if self.path != "/api/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size.")
                inputs = json.loads(self.rfile.read(length))
                result = predict(model, inputs)
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            self.send_json(200, result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{port} in your browser.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5050)
    serve(parser.parse_args().port)
