"""Wrapper tách từ tiếng Việt bằng VnCoreNLP (wseg) chạy theo chế độ batch."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, List

import requests

VNCORENLP_BASE_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master"
VNCORENLP_FILES = {
    "VnCoreNLP-1.2.jar": f"{VNCORENLP_BASE_URL}/VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab": f"{VNCORENLP_BASE_URL}/models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr": f"{VNCORENLP_BASE_URL}/models/wordsegmenter/wordsegmenter.rdr",
}

_DOC_MARKER_PREFIX = "XDOCBOUNDARY"
_EMPTY_PLACEHOLDER = "XEMPTYTEXTPLACEHOLDER"


def download_vncorenlp(save_dir: str | Path = "data/vncorenlp") -> Path:
    """Kiểm tra và tự động tải các file cần thiết của VnCoreNLP (wseg) nếu chưa có."""
    root = Path(save_dir)
    for rel_path, url in VNCORENLP_FILES.items():
        target = root / rel_path
        if target.exists() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Đang tải {rel_path} từ VnCoreNLP...")
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp_path, target)
    return root


class VnCoreNLPSegmenter:
    """Bộ tách từ mức từ (word-level) sử dụng VnCoreNLP-1.2.jar (`-annotators wseg`)."""

    def __init__(
        self,
        save_dir: str | Path = "data/vncorenlp",
        max_heap_size: str = "-Xmx2g",
        auto_download: bool = True,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.max_heap_size = max_heap_size
        if auto_download:
            download_vncorenlp(self.save_dir)
        self.jar_path = (self.save_dir / "VnCoreNLP-1.2.jar").resolve()
        if not self.jar_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {self.jar_path}. Hãy chạy download_vncorenlp() trước."
            )

    def segment_texts(self, texts: Iterable[str]) -> List[str]:
        """Tách từ hàng loạt cho danh sách văn bản, đảm bảo khớp 1-1 số lượng mẫu đầu vào."""
        items = ["" if t is None else str(t) for t in texts]
        if not items:
            return []

        with tempfile.TemporaryDirectory(prefix="vncorenlp_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            in_path = (tmp_path / "input.txt").resolve()
            out_path = (tmp_path / "output.txt").resolve()

            with open(in_path, "w", encoding="utf-8") as f:
                for idx, text in enumerate(items):
                    clean_line = " ".join(text.replace("\r", " ").replace("\n", " ").split())
                    if not clean_line:
                        clean_line = _EMPTY_PLACEHOLDER
                    f.write(f"{_DOC_MARKER_PREFIX}{idx}\n")
                    f.write(f"{clean_line}\n")
                # Marker kết thúc để chốt mẫu cuối cùng một cách tường minh
                f.write(f"{_DOC_MARKER_PREFIX}{len(items)}\n")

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
                raise RuntimeError(
                    f"VnCoreNLP chạy thất bại (code={proc.returncode}):\n"
                    f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
                )

            return self._parse_conll_output(out_path, len(items))

    def _parse_conll_output(self, out_path: Path, expected_count: int) -> List[str]:
        """Đọc file đầu ra dạng CoNLL của VnCoreNLP và ghép lại từng mẫu theo marker."""
        results: List[str] = []
        current_tokens: List[str] | None = None
        next_marker_idx = 0

        with open(out_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                token = parts[1]

                expected_marker = f"{_DOC_MARKER_PREFIX}{next_marker_idx}"
                if token == expected_marker:
                    if current_tokens is not None:
                        results.append(self._finalize_tokens(current_tokens))
                    current_tokens = [] if next_marker_idx < expected_count else None
                    next_marker_idx += 1
                elif current_tokens is not None:
                    current_tokens.append(token)

        if len(results) != expected_count:
            raise AssertionError(
                f"Số mẫu sau khi tách từ ({len(results)}) không khớp đầu vào ({expected_count})."
            )
        return results

    @staticmethod
    def _finalize_tokens(tokens: List[str]) -> str:
        filtered = [tok for tok in tokens if tok != _EMPTY_PLACEHOLDER]
        return " ".join(filtered).strip()

    def segment(self, text: str) -> str:
        """Tách từ cho một câu đơn lẻ."""
        res = self.segment_texts([text])
        return res[0] if res else ""
