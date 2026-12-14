"""Manage temporary WebRTC peer disconnections."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any


class PeerRecovery:
    """Give disconnected peers time to reconnect before cleanup."""

    def __init__(
        self,
        pc: Any,
        peer_id: str,
        cleanup: Callable[..., Awaitable[None]],
        grace_period: float = 5.0,
    ) -> None:
        if grace_period <= 0:
            raise ValueError("grace_period must be positive")

        self.pc = pc
        self.peer_id = peer_id
        self.cleanup = cleanup
        self.grace_period = grace_period
        self._disconnect_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def pending(self) -> bool:
        """Return whether a recovery timer is active."""
        return (
            self._disconnect_task is not None
            and not self._disconnect_task.done()
        )

    def _start_cleanup(self, reason: str) -> asyncio.Task[None]:
        """Start cleanup once and retain its task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(
                self.cleanup(
                    self.pc,
                    self.peer_id,
                    reason=reason,
                )
            )

        return self._cleanup_task

    def connection_changed(self, state: str) -> None:
        """React to changes in the peer connection state."""
        if self._closed:
            return

        if state == "disconnected":
            if not self.pending:
                self._disconnect_task = asyncio.create_task(
                    self._wait_for_recovery()
                )

        elif state == "connected":
            if self.pending:
                self._disconnect_task.cancel()
                self._disconnect_task = None

        elif state in ("failed", "closed"):
            self._closed = True
            self._cancel_timer()
            self._start_cleanup(
                reason=f"connectionState={state}"
            )

    async def _wait_for_recovery(self) -> None:
        """Clean up only if the peer remains disconnected."""
        try:
            await asyncio.sleep(self.grace_period)

            if (
                not self._closed
                and self.pc.connectionState == "disconnected"
            ):
                self._closed = True
                cleanup_task = self._start_cleanup(
                    reason="connectionState=disconnected_timeout"
                )
                await asyncio.shield(cleanup_task)

        except asyncio.CancelledError:
            raise

        finally:
            if self._disconnect_task is asyncio.current_task():
                self._disconnect_task = None

    def _cancel_timer(self) -> None:
        """Cancel and clear an active recovery timer."""
        task = self._disconnect_task

        if task is not None:
            self._disconnect_task = None
            if task is not asyncio.current_task():
                task.cancel()

    async def shutdown(self) -> None:
        """Stop the timer and wait for active cleanup."""
        self._closed = True

        timer_task = self._disconnect_task
        self._cancel_timer()

        if (
            timer_task is not None
            and timer_task is not asyncio.current_task()
        ):
            try:
                await timer_task
            except asyncio.CancelledError:
                pass

        cleanup_task = self._cleanup_task

        if (
            cleanup_task is not None
            and cleanup_task is not asyncio.current_task()
        ):
            await asyncio.shield(cleanup_task)