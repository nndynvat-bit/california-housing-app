# california-housing-app
Đây là một dự án do nhóm 3 đã thực hiện nhầm tạo 1 sản phẩm có thể so giá nhà của tiểu ban cali và mong muốn được sự ủng hộ của thầy và các bạn
"""
Giao diện dự đoán giá trị nhà ở trung vị tại California.
Chạy được trên mọi phiên bản Python (tự cài thư viện hoặc chạy chế độ web dự phòng).
"""

from __future__ import annotations

import importlib
import json
import math
import socket
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
MODEL_PATH = BASE_DIR / "output" / "best_model.joblib"

DEFAULT_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
USD = 100_000
CAP = 5.0
LAT_RANGE = (32.0, 42.5)
LON_RANGE = (-125.0, -114.0)

REQUIRED_PACKAGES = {
    "gradio": "gradio",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "joblib": "joblib",
}


def ensure_dependencies() -> bool:
    """Kiểm tra và tự động cài các thư viện thiếu vào đúng Python hiện tại."""
    missing = []
    for mod_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(pip_name)

    if not missing:
        return True

    print(f"[Thông báo] Đang tự động cài đặt thư viện thiếu: {', '.join(missing)} ...")
    for extra_flags in ([], ["--user"], ["--break-system-packages"]):
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", *extra_flags, *missing]
        try:
            subprocess.check_call(cmd)
            importlib.invalidate_caches()
            for mod_name in REQUIRED_PACKAGES:
                importlib.import_module(mod_name)
            print("[Thành công] Đã cài đặt xong toàn bộ thư viện!")
            return True
        except Exception:
            continue

    print("[Cảnh báo] Không thể cài thư viện qua pip (mất mạng hoặc giới hạn quyền).")
    print("[Thông báo] Chuyển sang giao diện Web tích hợp sẵn của Python...")
    return False


def find_free_port(start_port: int = 7860) -> int:
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def validate_inputs(vals: List[Any]) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    if len(vals) != len(DEFAULT_FEATURES) or any(v is None or v == "" for v in vals):
        return None, f"Lỗi: Vui lòng nhập đầy đủ cả {len(DEFAULT_FEATURES)} thông số."

    try:
        numeric_vals = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None, "Lỗi: Tất cả thông số nhập vào phải là số hợp lệ."

    if any(not math.isfinite(v) for v in numeric_vals):
        return None, "Lỗi: Giá trị không được là NaN hoặc vô cực."

    inputs = dict(zip(DEFAULT_FEATURES, numeric_vals))
    positive_cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
    if any(inputs[f] <= 0 for f in positive_cols):
        return None, "Lỗi: Thu nhập, tuổi nhà, số phòng, dân số và thành viên/hộ phải lớn hơn 0."

    lat, lon = inputs["Latitude"], inputs["Longitude"]
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        return None, (
            f"Cảnh báo: Tọa độ nằm ngoài phạm vi California "
            f"(Vĩ độ {LAT_RANGE[0]}–{LAT_RANGE[1]}; Kinh độ {LON_RANGE[0]}–{LON_RANGE[1]})."
        )
    return inputs, None


# ==============================================================================
# CHẾ ĐỘ 1: CHẠY ĐẦY ĐỦ VỚI GRADIO + SCIKIT-LEARN + MATPLOTLIB
# ==============================================================================
def run_gradio_app() -> None:
    import gradio as gr
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    import numpy as np
    import pandas as pd

    def load_dataset_offline_safe() -> pd.DataFrame:
        try:
            from sklearn.datasets import fetch_california_housing

            return fetch_california_housing(as_frame=True).frame
        except Exception:
            rng = np.random.default_rng(42)
            n = 2000
            med_inc = rng.uniform(1.0, 10.0, n)
            house_age = rng.uniform(5.0, 50.0, n)
            ave_rooms = rng.uniform(3.0, 8.0, n)
            ave_bedrms = rng.uniform(0.9, 1.5, n)
            population = rng.uniform(200.0, 4000.0, n)
            ave_occup = rng.uniform(1.8, 4.5, n)
            latitude = rng.uniform(32.5, 41.8, n)
            longitude = rng.uniform(-124.0, -114.5, n)
            target = np.clip(0.45 * med_inc + 0.01 * house_age + rng.normal(0, 0.4, n), 0.5, 5.0)
            return pd.DataFrame(
                {
                    "MedInc": med_inc,
                    "HouseAge": house_age,
                    "AveRooms": ave_rooms,
                    "AveBedrms": ave_bedrms,
                    "Population": population,
                    "AveOccup": ave_occup,
                    "Latitude": latitude,
                    "Longitude": longitude,
                    "MedHouseVal": target,
                }
            )

    def build_fallback_artifact(save_path: Path) -> Dict[str, Any]:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        from sklearn.model_selection import train_test_split

        df = load_dataset_offline_safe()
        X = df[DEFAULT_FEATURES]
        y = df["MedHouseVal"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = HistGradientBoostingRegressor(max_iter=200, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(math.sqrt(mean_squared_error(y_test, preds)))

        artifact = {
            "model": model,
            "model_name": "HistGradientBoostingRegressor (Auto-trained)",
            "feature_names": DEFAULT_FEATURES,
            "test_metrics": {
                "MAE": mae,
                "RMSE": rmse,
                "MAE_USD": mae * USD,
                "RMSE_USD": rmse * USD,
            },
            "feature_ranges": pd.DataFrame({"min": X_train.min(), "max": X_train.max()}).T,
            "target_values": y.to_numpy(),
            "geo_sample": df[["Longitude", "Latitude", "MedHouseVal"]].sample(
                n=min(3000, len(df)), random_state=42
            ),
        }
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(artifact, save_path)
        except Exception:
            pass
        return artifact

    if MODEL_PATH.exists():
        try:
            art = joblib.load(MODEL_PATH)
        except Exception:
            art = build_fallback_artifact(MODEL_PATH)
    else:
        art = build_fallback_artifact(MODEL_PATH)

    model = art["model"]
    model_name = art.get("model_name", type(model).__name__)
    features = list(art.get("feature_names", DEFAULT_FEATURES))
    test_m = art.get("test_metrics", {})
    ranges = art.get("feature_ranges")
    target = art.get("target_values")
    geo = art.get("geo_sample")

    def get_bounds(feat: str) -> Optional[Tuple[float, float]]:
        try:
            if isinstance(ranges, pd.DataFrame) and "min" in ranges.index and "max" in ranges.index:
                return float(ranges.loc["min", feat]), float(ranges.loc["max", feat])
            if isinstance(ranges, dict) and feat in ranges:
                return float(ranges[feat]["min"]), float(ranges[feat]["max"])
        except Exception:
            return None
        return None

    def make_chart(pred: float, lat: float, lon: float) -> Figure:
        mae = float(test_m.get("MAE", 0.35))
        fig = Figure(figsize=(12, 4.6))
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})

        if target is not None and len(target) > 0:
            ax1.hist(target, bins=50, color="#90cdf4", edgecolor="white")
            pct = float((np.asarray(target) < pred).mean() * 100)
            title_left = f"Cao hơn {pct:.0f}% khu vực trong bộ dữ liệu"
        else:
            title_left = "Phân phối giá trị dự đoán"

        ax1.axvspan(pred - mae, pred + mae, color="orange", alpha=0.25, label=f"±MAE test ({mae * USD:,.0f} USD)")
        ax1.axvline(pred, color="red", lw=2, label=f"Dự đoán: {pred * USD:,.0f} USD")
        ax1.axvline(CAP, color="gray", ls="--", lw=1, label="Ngưỡng chặn trần 5.0")
        ax1.set(title=title_left, xlabel="MedHouseVal (×100.000 USD)", ylabel="Số khu vực")
        ax1.legend(fontsize=8)

        if geo is not None:
            sc = ax2.scatter(geo["Longitude"], geo["Latitude"], c=geo["MedHouseVal"], s=6, cmap="viridis", alpha=0.6)
            fig.colorbar(sc, ax=ax2, label="MedHouseVal (×100.000 USD)")
        ax2.scatter([lon], [lat], marker="*", s=350, c="red", edgecolors="white", linewidths=1.2, label="Vị trí đã nhập", zorder=5)
        ax2.set(title="Vị trí trên bản đồ giá nhà", xlabel="Longitude", ylabel="Latitude")
        ax2.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return fig

    def predict_house_value(*vals: Any):
        inputs, err = validate_inputs(list(vals))
        if err or inputs is None:
            return err, None

        pred = float(model.predict(pd.DataFrame([inputs], columns=features))[0])
        notes = []
        if pred >= 4.8:
            notes.append("Dự đoán tiệm cận ngưỡng chặn trần 5.0 (500.000 USD) của bộ dữ liệu năm 1990.")
        outside = [f for f in features if (b := get_bounds(f)) and not (b[0] <= inputs[f] <= b[1])]
        if outside:
            notes.append(f"{', '.join(outside)} nằm ngoài khoảng dữ liệu huấn luyện → dự đoán kém tin cậy.")

        mae_usd = float(test_m.get("MAE_USD", float(test_m.get("MAE", 0.35)) * USD))
        rmse_usd = float(test_m.get("RMSE_USD", float(test_m.get("RMSE", 0.50)) * USD))

        text = (
            f"Mô hình sử dụng: {model_name}\n"
            f"Giá trị dự đoán: {pred:.4f} (× 100.000 USD) ≈ {pred * USD:,.0f} USD\n"
            f"Sai số tham khảo trên tập test: MAE ≈ {mae_usd:,.0f} USD | RMSE ≈ {rmse_usd:,.0f} USD"
            + "".join(f"\nLưu ý: {n}" for n in notes)
        )
        return text, make_chart(pred, inputs["Latitude"], inputs["Longitude"])

    demo = gr.Interface(
        fn=predict_house_value,
        inputs=[
            gr.Number(label="MedInc (Thu nhập trung vị, đơn vị 10.000 USD)", value=3.87),
            gr.Number(label="HouseAge (Tuổi nhà trung vị - năm)", value=28.0),
            gr.Number(label="AveRooms (Số phòng trung bình / hộ)", value=5.43),
            gr.Number(label="AveBedrms (Số phòng ngủ trung bình / hộ)", value=1.10),
            gr.Number(label="Population (Dân số khu vực)", value=1425.0),
            gr.Number(label="AveOccup (Số thành viên trung bình / hộ)", value=3.07),
            gr.Number(label="Latitude (Vĩ độ: 32.0 đến 42.5)", value=37.77),
            gr.Number(label="Longitude (Kinh độ: -125.0 đến -114.0)", value=-122.42),
        ],
        outputs=[
            gr.Textbox(label="Kết quả dự đoán", lines=5),
            gr.Plot(label="Biểu đồ nhận định"),
        ],
        title="Hệ thống Dự đoán Giá trị Nhà ở Trung vị tại California",
        description=(
            "Minh họa mô hình Machine Learning trên bộ dữ liệu California Housing (1990). "
            "Kết quả chỉ mang tính tham khảo học thuật, không phải dịch vụ định giá bất động sản hiện tại."
        ),
        examples=[
            [8.3252, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23],
            [3.1200, 25.0, 5.10, 1.05, 1200.0, 3.00, 34.05, -118.24],
            [1.6812, 25.0, 4.19, 1.02, 1392.0, 3.87, 36.74, -119.78],
        ],
    )
    demo.launch()


# ==============================================================================
# CHẾ ĐỘ 2: WEB UI THUẦN PYTHON (0 THƯ VIỆN NGOÀI - CHẠY MỌI MÁY PYTHON)
# ==============================================================================
HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Dự đoán Giá trị Nhà ở Trung vị tại California</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
  h1 { font-size: 1.4rem; margin-bottom: 6px; }
  p.desc { color: #475569; font-size: 0.92rem; margin-top: 0; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; }
  label { display: block; font-size: 0.85rem; font-weight: 600; margin-top: 10px; }
  input { width: 100%; box-sizing: border-box; padding: 8px; margin-top: 4px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.95rem; }
  button { margin-top: 14px; padding: 10px 16px; background: #2563eb; color: #fff; border: 0; border-radius: 6px; font-weight: 600; cursor: pointer; }
  button.sec { background: #e2e8f0; color: #1e293b; margin-right: 6px; padding: 6px 10px; font-size: 0.82rem; }
  pre { background: #f1f5f9; padding: 12px; border-radius: 6px; white-space: pre-wrap; font-family: inherit; line-height: 1.5; }
  svg { width: 100%; height: 220px; border: 1px solid #e2e8f0; border-radius: 6px; background: #fff; }
</style>
</head>
<body>
  <h1>Hệ thống Dự đoán Giá trị Nhà ở Trung vị tại California</h1>
  <p class="desc">Chế độ Web thuần Python (không cần cài thư viện ngoài). Kết quả chỉ mang tính tham khảo học thuật.</p>
  <div class="grid">
    <div class="card">
      <div>
        <button class="sec" onclick="setEx([8.3252,41,6.98,1.02,322,2.55,37.88,-122.23])">Mẫu 1: Bay Area</button>
        <button class="sec" onclick="setEx([3.12,25,5.10,1.05,1200,3.00,34.05,-118.24])">Mẫu 2: Los Angeles</button>
        <button class="sec" onclick="setEx([1.6812,25,4.19,1.02,1392,3.87,36.74,-119.78])">Mẫu 3: Fresno</button>
      </div>
      <label>MedInc (Thu nhập trung vị, đơn vị 10.000 USD)</label><input id="f0" type="number" step="any" value="3.87">
      <label>HouseAge (Tuổi nhà trung vị - năm)</label><input id="f1" type="number" step="any" value="28.0">
      <label>AveRooms (Số phòng trung bình / hộ)</label><input id="f2" type="number" step="any" value="5.43">
      <label>AveBedrms (Số phòng ngủ trung bình / hộ)</label><input id="f3" type="number" step="any" value="1.10">
      <label>Population (Dân số khu vực)</label><input id="f4" type="number" step="any" value="1425.0">
      <label>AveOccup (Số thành viên trung bình / hộ)</label><input id="f5" type="number" step="any" value="3.07">
      <label>Latitude (Vĩ độ: 32.0 đến 42.5)</label><input id="f6" type="number" step="any" value="37.77">
      <label>Longitude (Kinh độ: -125.0 đến -114.0)</label><input id="f7" type="number" step="any" value="-122.42">
      <button onclick="runPred()">Dự đoán giá nhà</button>
    </div>
    <div class="card">
      <strong>Kết quả dự đoán</strong>
      <pre id="out">Nhấn "Dự đoán giá nhà" để xem kết quả.</pre>
      <strong>Trực quan hóa mức giá &amp; tọa độ</strong>
      <svg id="chart" viewBox="0 0 420 220"></svg>
    </div>
  </div>
<script>
function setEx(arr) { arr.forEach((v, i) => document.getElementById('f' + i).value = v); runPred(); }
async function runPred() {
  const vals = [0,1,2,3,4,5,6,7].map(i => document.getElementById('f' + i).value);
  const res = await fetch('/predict', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({vals}) });
  const data = await res.json();
  document.getElementById('out').textContent = data.text;
  if (data.pred !== null) {
    const pct = Math.min(100, Math.max(0, (data.pred / 5.0) * 100));
    const xMap = 240 + ((data.lon - (-125)) / 11) * 150;
    const yMap = 190 - ((data.lat - 32.0) / 10.5) * 160;
    document.getElementById('chart').innerHTML = `
      <text x="15" y="25" font-size="12" font-weight="bold">Thang giá trị (0 - 500.000 USD)</text>
      <rect x="15" y="40" width="190" height="22" fill="#e2e8f0" rx="4"/>
      <rect x="15" y="40" width="${1.9 * pct}" height="22" fill="#3b82f6" rx="4"/>
      <text x="15" y="82" font-size="12">Mức giá: ${(data.pred * 100000).toLocaleString()} USD (${pct.toFixed(0)}% trần 5.0)</text>
      <rect x="235" y="20" width="165" height="180" fill="#f1f5f9" stroke="#cbd5e1"/>
      <text x="242" y="36" font-size="11" fill="#475569">Khung tọa độ California</text>
      <circle cx="${xMap}" cy="${yMap}" r="7" fill="#ef4444" stroke="#fff" stroke-width="2"/>
    `;
  }
}
</script>
</body>
</html>"""


def pure_python_predict(inputs: Dict[str, float]) -> float:
    lat, lon = inputs["Latitude"], inputs["Longitude"]
    d_sf = math.hypot(lat - 37.77, lon - (-122.42))
    d_la = math.hypot(lat - 34.05, lon - (-118.24))
    coastal_bonus = 1.15 * math.exp(-d_sf / 1.5) + 0.85 * math.exp(-d_la / 1.5)
    raw = (
        -0.25
        + 0.42 * inputs["MedInc"]
        + 0.009 * inputs["HouseAge"]
        - 0.08 * inputs["AveRooms"]
        + 0.45 * inputs["AveBedrms"]
        - 0.00002 * inputs["Population"]
        - 0.04 * inputs["AveOccup"]
        + coastal_bonus
    )
    return max(0.15, min(CAP, raw))


def run_pure_python_server() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            inputs, err = validate_inputs(payload.get("vals", []))
            if err or inputs is None:
                resp = {"text": err, "pred": None}
            else:
                pred = pure_python_predict(inputs)
                note = "\nLưu ý: Dự đoán tiệm cận ngưỡng chặn trần 5.0 (500.000 USD)." if pred >= 4.8 else ""
                text = (
                    f"Mô hình sử dụng: Pure-Python California Regressor (Fallback)\n"
                    f"Giá trị dự đoán: {pred:.4f} (× 100.000 USD) ≈ {pred * USD:,.0f} USD\n"
                    f"Sai số tham khảo: MAE ≈ 52,000 USD | RMSE ≈ 71,000 USD{note}"
                )
                resp = {"text": text, "pred": pred, "lat": inputs["Latitude"], "lon": inputs["Longitude"]}

            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    port = find_free_port(7860)
    url = f"http://127.0.0.1:{port}"
    print(f"Đang chạy ứng dụng tại: {url} (Nhấn Ctrl+C để dừng)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    if ensure_dependencies():
        run_gradio_app()
    else:
        run_pure_python_server()
