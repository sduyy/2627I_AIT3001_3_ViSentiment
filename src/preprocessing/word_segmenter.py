import os
import subprocess
import tempfile
from pathlib import Path

import requests

VNCORENLP_BASE_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master"
VNCORENLP_FILES = {
    "VnCoreNLP-1.2.jar": f"{VNCORENLP_BASE_URL}/VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab": f"{VNCORENLP_BASE_URL}/models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr": f"{VNCORENLP_BASE_URL}/models/wordsegmenter/wordsegmenter.rdr",
}

_DOC_MARKER = "XDOCBOUNDARY"
_EMPTY_PH = "XEMPTYTEXTPLACEHOLDER"


def download_vncorenlp(save_dir="data/vncorenlp"):
    root = Path(save_dir)
    for rel, url in VNCORENLP_FILES.items():
        dst = root / rel
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", rel)
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, dst)
    return root


class VnCoreNLPSegmenter:
    def __init__(self, save_dir="data/vncorenlp", max_heap_size="-Xmx2g", auto_download=True):
        self.save_dir = Path(save_dir)
        self.max_heap_size = max_heap_size
        if auto_download:
            download_vncorenlp(self.save_dir)
        self.jar_path = (self.save_dir / "VnCoreNLP-1.2.jar").resolve()
        if not self.jar_path.exists():
            raise FileNotFoundError(f"Missing {self.jar_path}")

    def segment_texts(self, texts):
        items = ["" if t is None else str(t) for t in texts]
        if not items:
            return []

        with tempfile.TemporaryDirectory(prefix="vncorenlp_") as tmp_dir:
            tmp = Path(tmp_dir)
            in_path = (tmp / "input.txt").resolve()
            out_path = (tmp / "output.txt").resolve()

            with open(in_path, "w", encoding="utf-8") as f:
                for i, text in enumerate(items):
                    line = " ".join(text.replace("\r", " ").replace("\n", " ").split()) or _EMPTY_PH
                    f.write(f"{_DOC_MARKER}{i}\n{line}\n")
                f.write(f"{_DOC_MARKER}{len(items)}\n")

            cmd = [
                "java",
                "-Dfile.encoding=UTF-8",
                self.max_heap_size,
                "-jar",
                str(self.jar_path),
                "-fin",
                str(in_path),
                "-fout",
                str(out_path),
                "-annotators",
                "wseg",
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(self.save_dir.resolve()),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                raise RuntimeError(f"VnCoreNLP failed (code={proc.returncode}):\n{proc.stderr}")

            return self._parse_conll(out_path, len(items))

    def _parse_conll(self, out_path, n_expected):
        results = []
        cur = None
        next_idx = 0

        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                tok = parts[1]
                if tok == f"{_DOC_MARKER}{next_idx}":
                    if cur is not None:
                        results.append(" ".join(t for t in cur if t != _EMPTY_PH).strip())
                    cur = [] if next_idx < n_expected else None
                    next_idx += 1
                elif cur is not None:
                    cur.append(tok)

        assert len(results) == n_expected, f"Segmented count mismatch: {len(results)} != {n_expected}"
        return results

    def segment(self, text):
        res = self.segment_texts([text])
        return res[0] if res else ""
