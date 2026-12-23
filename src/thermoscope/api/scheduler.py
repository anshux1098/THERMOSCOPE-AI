"""Optional APScheduler background polling for NASA FIRMS NRT ingestion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from thermoscope.core.logging import get_logger

logger = get_logger(__name__)


class PollingScheduler:
    """Thin wrapper over APScheduler that stays a clean no-op when disabled."""

    def __init__(self) -> None:
        self._scheduler: Any = None

    @property
    def running(self) -> bool:
        return bool(self._scheduler is not None and getattr(self._scheduler, "running", False))

    def start(
        self,
        *,
        enabled: bool,
        cron_expression: str,
        job_fn: Callable[[], Any],
    ) -> bool:
        """Start background cron job iff enabled and APScheduler is installed."""
        if not enabled:
            logger.info("FIRMS polling scheduler disabled (ENABLE_SCHEDULER=false).")
            return False
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
        except ImportError:
            logger.warning(
                "ENABLE_SCHEDULER=true but apscheduler is not installed "
                "(install with `pip install -e \".[scheduler]\"`)."
            )
            return False

        parts = cron_expression.split()
        if len(parts) != 5:
            logger.error("Invalid FIRMS_POLL_CRON '%s' (expected 5 cron fields).", cron_expression)
            return False

        scheduler = BackgroundScheduler()
        scheduler.add_job(
            job_fn,
            trigger=CronTrigger.from_crontab(cron_expression),
            id="firms_nrt_poll",
            replace_existing=True,
            max_instances=1,
        )
        scheduler.start()
        self._scheduler = scheduler
        logger.info("Started FIRMS polling scheduler (%s).", cron_expression)
        return True

    def stop(self) -> None:
        if self._scheduler is not None:
            try:
                self._scheduler.shutdown(wait=False)
            except Exception as exc:  # pragma: no cover
                logger.warning("Error shutting down scheduler: %s", exc)
            self._scheduler = None
