class WandbLogger:
    def __init__(
        self,
        project="visentiment",
        run_name="",
        config=None,
        mode="offline",
        tags=None,
        save_dir=".",
        group=None,
        job_type=None,
        entity=None,
    ):
        self.mode = mode
        self.run = None
        self.run_url = ""

        if mode == "disabled":
            return

        try:
            import wandb

            kwargs = {
                "project": project,
                "name": run_name or None,
                "config": config or {},
                "mode": mode,
                "tags": tags,
                "dir": str(save_dir),
                "reinit": "finish_previous",
            }
            if group:
                kwargs["group"] = group
            if job_type:
                kwargs["job_type"] = job_type
            if entity:
                kwargs["entity"] = entity

            self.run = wandb.init(**kwargs)
            if self.run is not None:
                self.run_url = getattr(self.run, "url", "") or str(getattr(self.run, "dir", ""))
        except Exception as e:
            print(f"wandb init failed ({mode}): {e} -> disabled")
            self.run = None
            self.mode = "disabled"

    def log(self, metrics, step=None):
        if self.run is None:
            return
        if step is not None:
            self.run.log(metrics, step=step)
        else:
            self.run.log(metrics)

    def log_image(self, key, image_path, caption=None):
        if self.run is None:
            return
        import wandb

        self.run.log({key: wandb.Image(str(image_path), caption=caption)})

    def log_table(self, key, dataframe):
        if self.run is None:
            return
        import wandb

        self.run.log({key: wandb.Table(dataframe=dataframe)})

    def log_summary(self, summary):
        if self.run is None:
            return
        for k, v in summary.items():
            self.run.summary[k] = v

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.run = None
