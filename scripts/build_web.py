"""Build the static online demo (no server): the model runs in the browser.

    python scripts/build_web.py            -> web_dist/

The web interface is the same as the FastAPI app; engine.js replaces the server
with ONNX Runtime Web. The output folder can be served by any static host
(Hugging Face Static Space, GitHub Pages).
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web_dist"
ORT_VERSION = "1.20.1"
ORT_TARBALL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
# the WebAssembly build of ONNX Runtime is served from the site itself (public CDNs
# such as jsdelivr are not reachable from every network)
ORT_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs")

SPACE_README = """---
title: Age & Gender Estimation
emoji: 🙂
colorFrom: indigo
colorTo: pink
sdk: static
pinned: false
license: mit
short_description: Age & gender estimation in the browser
---

Age and gender estimation from a face photo or a live webcam.
The models run in your browser with ONNX Runtime Web: images never leave your device.

Source code: https://github.com/LynuroOfficial/age-gender-estimation
"""


def dynamic_yunet(src: Path, dst: Path) -> None:
    """YuNet's ONNX file declares a fixed 640x640 input, but the network is fully
    convolutional. OpenCV runs it at the photo's own size (padded to a multiple of 32);
    making the input size dynamic lets the browser do the same, so the eye landmarks,
    and therefore the alignment and the age, match the Python server."""
    import onnx

    m = onnx.load(str(src))
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "H", "W"
    for out in m.graph.output:
        out.type.tensor_type.shape.dim[1].dim_param = "N"
    del m.graph.value_info[:]
    onnx.save(m, str(dst))


def vendor_ort(dst: Path) -> None:
    import io
    import tarfile
    import urllib.request

    dst.mkdir(parents=True)
    with urllib.request.urlopen(ORT_TARBALL, timeout=120) as r:
        tar = tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz")
    for name in ORT_FILES:
        (dst / name).write_bytes(tar.extractfile(f"package/dist/{name}").read())


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "app" / "static", OUT / "static", ignore=shutil.ignore_patterns("index.html"))

    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    vendor_ort(OUT / "static" / "ort")
    engine = (
        '  <script src="static/ort/ort.wasm.min.js"></script>\n'
        '  <script>ort.env.wasm.wasmPaths = new URL("static/ort/", location.href).href;</script>\n'
        '  <script src="static/engine.js"></script>\n'
    )
    marker = '  <script src="static/app.js" defer></script>'
    assert marker in html
    html = html.replace(marker, engine + marker)
    (OUT / "index.html").write_text(html, encoding="utf-8")

    (OUT / "models").mkdir()
    for src in ("models/age_gender_mobilenetv3.onnx", "models/age_calibration.json"):
        shutil.copy2(ROOT / src, OUT / "models" / Path(src).name)
    dynamic_yunet(ROOT / "assets/face_detection_yunet_2023mar.onnx", OUT / "models/face_detection_yunet_2023mar.onnx")

    (OUT / "README.md").write_text(SPACE_README, encoding="utf-8")
    print(f"built {OUT}")


if __name__ == "__main__":
    main()
