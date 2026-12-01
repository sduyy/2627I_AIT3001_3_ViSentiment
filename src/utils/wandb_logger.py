"""Wrapper ghi log thực nghiệm lên Weights & Biases (hỗ trợ offline/online/disabled)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


class WandbLogger:
    """Quản lý vòng đời một run Weights & Biases an toàn, không làm gián đoạn huấn luyện."""

    def __init__(
        self,
        project: str = "visentiment",
        run_name: str = "",
        config: Optional[Dict[str, Any]] = None,
        mode: str = "offline",
        tags: Optional[List[str]] = None,
        save_dir: str | Path = ".",
        group: Optional[str] = None,
        job_type: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> None:
        self.mode = mode
        self.run = None
        self.run_url = ""

        if mode == "disabled":
            return

        try:
            import wandb

            init_kwargs: Dict[str, Any] = {
                "project": project,
                "name": run_name or None,
                "config": config or {},
                "mode": mode,
                "tags": tags,
                "dir": str(save_dir),
                "reinit": "finish_previous",
            }
            if group:
                init_kwargs["group"] = group
            if job_type:
                init_kwargs["job_type"] = job_type
            if entity:
                init_kwargs["entity"] = entity

            self.run = wandb.init(**init_kwargs)
            if self.run is not None:
                self.run_url = getattr(self.run, "url", "") or str(
                    getattr(self.run, "dir", "")
                )
        except Exception as exc:
            print(f"[W&B] Không thể khởi tạo mode='{mode}' ({exc}). Chuyển sang disabled.")
            self.run = None
            self.mode = "disabled"

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Ghi log các chỉ số theo từng bước/epoch."""
        if self.run is None:
            return
        if step is not None:
            self.run.log(metrics, step=step)
        else:
            self.run.log(metrics)

    def log_image(
        self,
        key: str,
        image_path: str | Path,
        caption: Optional[str] = None,
    ) -> None:
        """Ghi log biểu đồ (Confusion Matrix, Learning Curve, Attention Map) lên W&B."""
        if self.run is None:
            return
        try:
            import wandb

            self.run.log({key: wandb.Image(str(image_path), caption=caption)})
        except Exception as exc:
            print(f"[W&B] Không thể log ảnh '{key}' ({exc}).")

    def log_table(self, key: str, dataframe: Any) -> None:
        """Ghi log bảng dữ liệu (pandas DataFrame) lên W&B."""
        if self.run is None:
            return
        try:
            import wandb

            self.run.log({key: wandb.Table(dataframe=dataframe)})
        except Exception as exc:
            print(f"[W&B] Không thể log bảng '{key}' ({exc}).")

    def log_summary(self, summary: Dict[str, Any]) -> None:
        """Cập nhật bảng summary cuối cùng của run."""
        if self.run is None:
            return
        for key, value in summary.items():
            self.run.summary[key] = value

    def finish(self) -> None:
        """Kết thúc run và ghi đầy đủ dữ liệu xuống đĩa/server."""
        if self.run is not None:
            self.run.finish()
            self.run = None
