"""Composer integration: model wrapper, metrics, and callbacks."""

import datetime
import logging
import time
from collections.abc import Mapping
from typing import Any, Literal

import torch
from composer.callbacks import CheckpointSaver
from composer.core import Callback, State, Timestamp, TimeUnit
from composer.loggers import ConsoleLogger, Logger
from composer.models import ComposerModel
from composer.utils import dist, get_save_filename
from torchmetrics import Metric

from src.models.common import LMOutput
from src.models.hidden_state_predictor import HiddenStatePredictorTraining
from src.models.seed import SEED

log = logging.getLogger(__name__)


class Loss(Metric):
    """Mean of the per-batch losses."""

    full_state_update = False

    def __init__(self, dist_sync_on_step: bool = False, field: str = "loss"):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.field = field
        self.add_state("sum_loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_batches", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, output: LMOutput, target: Any = None) -> None:
        # A noisy Jacobi batch can have no clean supervised positions.
        if self.field in output:
            self.sum_loss += output[self.field]
            self.total_batches += 1

    def compute(self) -> torch.Tensor:
        return self.sum_loss / self.total_batches


class AcceptedTokensPerPass(Metric):
    """Draft tokens the target accepts each time the drafter has filled a block,
    in greedy decoding (`SEED._greedy_rounds`). The target's own correction/bonus
    token is not counted.

    `SEEDDiffusion` fills a block in one forward pass, `SEED` in ``block_size``
    passes of one token each, so for `SEED` this is per block, not per token.
    A drafter with ``num_steps`` > 1 drafts a block that many times: ``step`` is the
    index of the draft to verify, by default the last one, as in real decoding."""

    full_state_update = False

    def __init__(self, step: int = -1, dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.step = step
        self.add_state("total_accepted", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total_passes", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, output: LMOutput, target: Any = None) -> None:
        accepted_tokens = output["accepted_tokens"][self.step]
        self.total_accepted += accepted_tokens.sum()
        self.total_passes += accepted_tokens.numel()

    def compute(self) -> torch.Tensor:
        return self.total_accepted / self.total_passes


class RelativeError(Metric):
    """Mean of the per-batch relative errors ||z - h|| / ||h|| of the predicted
    encoder outputs (`HiddenStatePredictorTraining`, evaluation only)."""

    full_state_update = False

    def __init__(self, dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("sum_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_batches", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, output: Any, target: Any = None) -> None:
        if "relative_error" in output:
            self.sum_error += output["relative_error"]
            self.total_batches += 1

    def compute(self) -> torch.Tensor:
        return self.sum_error / self.total_batches


def _metrics(model: torch.nn.Module, is_train: bool) -> dict[str, Metric]:
    metrics = {"Loss": Loss()}
    if isinstance(model, SEED) and not is_train:
        metrics["AcceptedTokensPerPass"] = AcceptedTokensPerPass()
        # What verifying an earlier draft instead would give.
        for step in range(model.num_steps - 1):
            metrics[f"AcceptedTokensStep{step + 1}"] = AcceptedTokensPerPass(step)
    if isinstance(model, HiddenStatePredictorTraining):
        if not is_train:
            metrics["RelativeError"] = RelativeError()
        if model.objective == "kl":
            metrics["ForwardKL"] = Loss(field="kl_loss")
            metrics["CleanSmoothL1"] = Loss(field="hidden_loss")
    return metrics


class ComposerLM(ComposerModel):
    """Wrap a model whose forward takes the collated batch and returns `LMOutput`."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.train_metrics = _metrics(model, is_train=True)
        self.val_metrics = _metrics(model, is_train=False)

    def forward(self, batch: dict[str, torch.Tensor]) -> LMOutput:
        return self.model(**batch)

    def loss(self, outputs: LMOutput, batch: Any) -> torch.Tensor:
        return outputs["loss"]

    def get_metrics(self, is_train: bool = False) -> dict[str, Metric]:
        return self.train_metrics if is_train else self.val_metrics

    def update_metric(self, batch: Any, outputs: LMOutput, metric: Metric) -> None:
        metric.update(outputs)


class ReportOnlyModelMetrics(Callback):
    """Report only the metrics of `ComposerLM` (logged as ``metrics/train/Loss``
    etc.) to W&B and the console, not the series Composer adds on its own
    (``time/*``, ``trainer/*``, ``loss/train/total``, other callbacks).
    `TrainingProgress` adds a line of its own to the console log only."""

    def init(self, state: State, logger: Logger) -> None:
        log_metrics = logger.log_metrics

        def log_model_metrics(
            metrics: dict[str, float], step: int | None = None
        ) -> None:
            metrics = {k: v for k, v in metrics.items() if k.startswith("metrics/")}
            if metrics:
                log_metrics(metrics, step)

        logger.log_metrics = log_model_metrics


class TrainingProgress(Callback):
    """Add a line with tokens seen, elapsed time, and remaining time to every
    training entry of the console log, e.g.

        [epoch=1][batch=1000/27679]:
             Train metrics/train/Loss: 1.5990
             Train tokens seen: 31.02M, elapsed: 2h 55m, remaining: 8d 21h 03m (...)

    It prints the line itself and logs nothing, so W&B and other loggers are
    unaffected.

    - tokens seen: non-padding tokens (``attention_mask``) of all training
      batches so far, summed over ranks.
    - elapsed: wall-clock time spent in `Trainer.fit`, evaluation and
      checkpointing included. Saved in checkpoints, so it continues when a run
      resumes; time between the last checkpoint and a crash is not counted.
    - remaining: elapsed x (batches left / batches done), i.e. at the run's
      average speed so far, evaluation included.

    A run resumed from a checkpoint saved without this callback starts from
    estimates, marked "~": tokens = samples seen x the mean length of 1,024
    random training examples; elapsed = Composer's training wall-clock time,
    which leaves out evaluation.
    """

    def __init__(self) -> None:
        self.tokens = 0
        self.elapsed_before = 0.0  # seconds spent before this process's fit
        self.approximate = False
        self._restored = False
        self._fit_start: float | None = None
        self._batch_tokens: torch.Tensor | int = 0
        self._epoch_batches: int | None = None

    def init(self, state: State, logger: Logger) -> None:
        for destination in logger.destinations:
            if isinstance(destination, ConsoleLogger):
                self._add_progress_line(destination, state)

    def _add_progress_line(self, console: ConsoleLogger, state: State) -> None:
        log_to_console = console.log_to_console

        def log_to_console_with_progress(*args: Any, **kwargs: Any) -> None:
            log_to_console(*args, **kwargs)
            is_train = kwargs.get("is_train", args[3] if len(args) > 3 else True)
            if is_train and dist.get_global_rank() == 0:
                print(
                    f"\t Train {self._progress(state)}", file=console.stream, flush=True
                )

        console.log_to_console = log_to_console_with_progress

    def fit_start(self, state: State, logger: Logger) -> None:
        self._fit_start = time.monotonic()
        self._set_epoch_batches(state)
        if not self._restored and int(state.timestamp.batch) > 0:
            self.elapsed_before = state.timestamp.total_wct.total_seconds()
            mean_tokens = _mean_tokens_per_example(state.train_dataloader)
            self.tokens = round(int(state.timestamp.sample) * mean_tokens)
            self.approximate = True

    def epoch_start(self, state: State, logger: Logger) -> None:
        self._set_epoch_batches(state)

    def _set_epoch_batches(self, state: State) -> None:
        if state.dataloader_label == "train" and state.dataloader_len is not None:
            self._epoch_batches = int(state.dataloader_len)

    def after_dataloader(self, state: State, logger: Logger) -> None:
        self._batch_tokens = _num_tokens(state.batch)

    # Before BATCH_END, when the console logger prints.
    def after_train_batch(self, state: State, logger: Logger) -> None:
        tokens = torch.as_tensor(self._batch_tokens, dtype=torch.long).reshape(1)
        tokens = state.device.tensor_to_device(tokens)
        dist.all_reduce(tokens, reduce_operation="SUM")
        self.tokens += int(tokens.item())
        self._batch_tokens = 0

    def _elapsed(self) -> float:
        if self._fit_start is None:
            return self.elapsed_before
        return self.elapsed_before + time.monotonic() - self._fit_start

    def _fraction_done(self, state: State) -> float | None:
        if state.max_duration is None:
            return None
        if state.max_duration.unit == TimeUnit.EPOCH:
            if not self._epoch_batches:
                return None
            total = state.max_duration.value * self._epoch_batches
            return int(state.timestamp.batch) / total
        return float(state.get_elapsed_duration().value)

    def _progress(self, state: State) -> str:
        approx = "~" if self.approximate else ""
        elapsed = self._elapsed()
        text = (
            f"tokens seen: {approx}{_format_count(self.tokens)}, "
            f"elapsed: {approx}{_format_duration(elapsed)}, remaining: "
        )
        done = self._fraction_done(state)
        if not done:
            return text + "n/a"
        remaining = max(0.0, elapsed * (1 - done) / done)
        eta = datetime.datetime.now() + datetime.timedelta(seconds=remaining)
        return text + f"{_format_duration(remaining)} (ETA {eta:%Y-%m-%d %H:%M})"

    def state_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "elapsed": self._elapsed(),
            "approximate": self.approximate,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.tokens = int(state["tokens"])
        self.elapsed_before = float(state["elapsed"])
        self.approximate = bool(state.get("approximate", False))
        self._restored = True


def _num_tokens(batch: Any) -> torch.Tensor | int:
    """Non-padding tokens of a batch or example."""
    if isinstance(batch, Mapping):
        if "attention_mask" in batch:
            return batch["attention_mask"].sum()
        if "input_ids" in batch:
            return batch["input_ids"].numel()
    return 0


def _mean_tokens_per_example(dataloader: Any, num_examples: int = 1024) -> float:
    dataset = getattr(dataloader, "dataset", None)
    if dataset is None or len(dataset) == 0:
        return 0.0
    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(dataset), generator=generator)[:num_examples]
    return sum(int(_num_tokens(dataset[i])) for i in indices.tolist()) / len(indices)


def _format_count(count: int) -> str:
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if count >= scale:
            return f"{count / scale:.2f}{suffix}"
    return str(count)


def _format_duration(seconds: float) -> str:
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s"


class SaveBestCheckpointing(CheckpointSaver):
    """Save a checkpoint after each evaluation that improves the monitored metric.

    Args:
        metric_to_monitor: ``"<train|eval>/<metric_name>"``, e.g. ``"eval/loss"``.
        mode: Whether lower (``"min"``) or higher (``"max"``) is better.
        args, kwargs: Passed to `CheckpointSaver`.
    """

    def __init__(
        self,
        metric_to_monitor: str,
        mode: Literal["min", "max"] = "min",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.metric_to_monitor = metric_to_monitor
        self.train_or_eval, _, self.metric_name = metric_to_monitor.partition("/")
        self.mode = mode
        self.best_value = None
        self.latest_filename = None

    def _improved(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return (
            value < self.best_value if self.mode == "min" else value > self.best_value
        )

    def eval_end(self, state: State, logger: Logger) -> None:
        metrics = (
            state.train_metric_values
            if self.train_or_eval == "train"
            else state.eval_metric_values
        )
        metrics = {
            key.lower(): (value.item() if isinstance(value, torch.Tensor) else value)
            for key, value in metrics.items()
        }
        if self.metric_name not in metrics:
            raise ValueError(f"Metric {self.metric_name} not found in {list(metrics)}")
        value = metrics[self.metric_name]
        if self._improved(value):
            save_filename = get_save_filename(
                state, self.filename.format(state, keep_placeholders=True)
            )
            log.info(
                f"Best {self.metric_name} attained: {value}. "
                f"Saving checkpoint to {save_filename}."
            )
            self.best_value = value
            self._save_checkpoint(state, logger)

    # Only save on improvement, never on the regular save interval.
    def batch_checkpoint(self, state: State, logger: Logger) -> None:
        pass

    def epoch_checkpoint(self, state: State, logger: Logger) -> None:
        pass

    def iteration_checkpoint(self, state: State, logger: Logger) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        state_dict = super().state_dict()
        # Store the best value alongside each checkpoint so it survives resumption.
        state_dict["all_saved_checkpoints_to_timestamp"] = [
            (
                filename,
                timestamp.state_dict(),
                {
                    "metric_to_monitor": self.metric_to_monitor,
                    "mode": self.mode,
                    "best_value": self.best_value,
                },
            )
            for filename, timestamp in self.all_saved_checkpoints_to_timestamp.items()
        ]
        return state_dict

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for filename, timestamp_state, metric in state.get(
            "all_saved_checkpoints_to_timestamp", []
        ):
            timestamp = Timestamp()
            timestamp.load_state_dict(timestamp_state)
            self.all_saved_checkpoints_to_timestamp[filename] = timestamp
            self.best_value = metric["best_value"]
