"""Offset Sync Controller: per-zone device offset synchronisation so Tado sees the external sensor's reading."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import logging
from statistics import median
import time
from typing import TYPE_CHECKING, Any

import aiohttp

from .const import (
    DEVICE_OFFSET_MAX,
    DEVICE_OFFSET_MIN,
    SMART_VALVE_CLOUD_RATE_LIMIT,
    SMART_VALVE_DEBOUNCE_WINDOW,
    SVC_OFFSET_FAST_CHANGE,
    SVC_OFFSET_MAX_STEP,
    SVC_OFFSET_MIN_CHANGE,
    SVC_OFFSET_SENSOR_MAX_SPAN,
    SVC_OFFSET_SENSOR_WINDOW,
    SVC_OFFSET_SETTLE_MAX,
    SVC_OFFSET_SLOW_INTERVAL,
    SVC_OFFSET_TARGET_MARGIN,
    SVC_OFFSET_TRV_EPSILON,
    SVC_OFFSET_WRITE_INTERVAL,
)

if TYPE_CHECKING:
    from homeassistant.core import CALLBACK_TYPE, HomeAssistant

    from .coordinator import TadoDataUpdateCoordinator

from .climate_helpers import SensorProxy, subscribe_external_sensors
from .exceptions import TadoAuthError, TadoBlockedError, TadoRateLimitError
from .fetch_plan import KIND_OFFSETS_FIRST_LOAD
from .polling import is_daytime
from .zone_signals import fresher_than

_LOGGER = logging.getLogger(__name__)

_EXTERNAL_WRITE_PAUSE: float = SMART_VALVE_CLOUD_RATE_LIMIT


@dataclass
class OffsetSyncRuntime:
    """In-memory runtime state for one zone's offset sync controller."""

    last_written_offset: float | None = None
    last_offset_write_ts: float | None = None
    paused_until_ts: float | None = None
    # Zone-fetch time at the last confirmed write; is_settling holds the next write until a newer zone fetch has landed.
    zone_fetch_at_last_write: datetime | None = None
    # inside_temperature at the last write; a newer epoch alone doesn't prove this zone's reading refreshed.
    inside_temp_at_last_write: float | None = None
    # (monotonic time, value) of recent external readings, for the median and the disturbance check.
    external_samples: deque[tuple[float, float]] = field(default_factory=deque)
    # When the current unbroken run of external readings began; no write before it fills the window.
    external_samples_since: float | None = None
    unsub_external_sensors: list[CALLBACK_TYPE] = field(default_factory=list)
    # Set by _stop() (deactivate or discard) so late sensor callbacks and queued debounces do nothing.
    deactivated: bool = False
    # Set by discard(): nothing may be saved for this controller, it failed to start or its zone id changed hands.
    discarded: bool = False


@dataclass(frozen=True)
class OffsetCalc:
    """Result of calculate_desired_offset: the clamped value and which device limit, if any, the raw value overshot."""

    value: float
    clamp_direction: str


class OffsetSyncController:
    """Per-zone offset sync controller that writes device offsets to match the external sensor."""

    def __init__(
        self,
        hass: HomeAssistant,
        coordinator: TadoDataUpdateCoordinator,
        zone_id: str,
    ) -> None:
        self._hass = hass
        self._coordinator = coordinator
        self._zone_id = zone_id

        self._zcm = coordinator.zone_config_manager
        self._api_client = coordinator.api_client
        self._action_debouncer = coordinator.action_debouncer

        self._runtime = OffsetSyncRuntime()

        # The sensor-change handler sets this to "sensor" so the debug log shows what triggered an evaluation.
        self._last_trigger: str = "poll"
        self._withheld_logged: bool = False
        self._awaiting_fetch_logged: bool = False
        # The cloud offset read is held back until the first real zone update after a restart.
        self._offset_load_pending: bool = False
        self._first_load_wait_logged: bool = False

    @property
    def is_first_load_pending(self) -> bool:
        """True while the first offset read after a restart is still owed."""
        return self._offset_load_pending

    @property
    def zone_id(self) -> str:
        """Return the zone ID this controller manages."""
        return self._zone_id

    @staticmethod
    def calculate_desired_offset(
        inside_temperature: float,
        current_device_offset: float,
        external_temp: float,
        max_step: float,
    ) -> OffsetCalc:
        """Return the offset that would make Tado show external_temp, stepped by at most max_step and clamped to the device limits."""
        trv_raw = inside_temperature - current_device_offset
        raw_desired = external_temp - trv_raw
        stepped = max(
            current_device_offset - max_step,
            min(raw_desired, current_device_offset + max_step),
        )
        clamped = round(max(DEVICE_OFFSET_MIN, min(stepped, DEVICE_OFFSET_MAX)), 1)

        if raw_desired > DEVICE_OFFSET_MAX:
            direction = "hit_max"
        elif raw_desired < DEVICE_OFFSET_MIN:
            direction = "hit_min"
        else:
            direction = "none"

        return OffsetCalc(value=clamped, clamp_direction=direction)

    @staticmethod
    def should_write(
        desired_offset: float,
        current_offset: float,
        min_change: float = SVC_OFFSET_MIN_CHANGE,
    ) -> bool:
        """Return True when the desired offset differs enough to warrant a write."""
        return round(abs(desired_offset - current_offset), 6) >= min_change

    @staticmethod
    def is_far_from_target(target: float | None, inside_temperature: float, external_temp: float) -> bool:
        """Return True when both readings are well above, or both well below, the target, so an offset write would only wake the valve."""
        if target is None:
            return False
        low, high = sorted((inside_temperature, external_temp))
        return low >= target + SVC_OFFSET_TARGET_MARGIN or high <= target - SVC_OFFSET_TARGET_MARGIN

    def _log_decision(self, trigger: str, outcome: str, **fields: Any) -> None:
        if not _LOGGER.isEnabledFor(logging.DEBUG):
            return
        parts = [f"zone={self._zone_id}", f"trigger={trigger}", f"outcome={outcome}"]
        for key, value in fields.items():
            if value is None:
                parts.append(f"{key}=None")
            elif isinstance(value, float):
                parts.append(f"{key}={value:.2f}")
            else:
                parts.append(f"{key}={value}")
        _LOGGER.debug("Offset Sync decision: %s", " ".join(parts))

    def is_rate_limited(self, change: float) -> bool:
        """Return True while a write must wait: briefly for a large change, much longer for a small one, since each write can move the valve."""
        last_ts = self._runtime.last_offset_write_ts
        if last_ts is None:
            return False
        interval = SVC_OFFSET_WRITE_INTERVAL if change >= SVC_OFFSET_FAST_CHANGE else SVC_OFFSET_SLOW_INTERVAL
        return (time.monotonic() - last_ts) < interval

    def add_external_sample(self, value: float) -> tuple[float, float]:
        """Record an external reading and return the median and the span of the recent window."""
        now = time.monotonic()
        samples = self._runtime.external_samples
        if not samples or samples[-1][0] < now - SVC_OFFSET_SENSOR_WINDOW:
            self._runtime.external_samples_since = now
        samples.append((now, value))
        while samples[0][0] < now - SVC_OFFSET_SENSOR_WINDOW:
            samples.popleft()
        values = [v for _, v in samples]
        return median(values), max(values) - min(values)

    def is_sensor_warming_up(self) -> bool:
        """Return True until the external readings fill the window, so a start, a sensor change or a dropout never writes from a few values."""
        since = self._runtime.external_samples_since
        return since is None or time.monotonic() - since < SVC_OFFSET_SENSOR_WINDOW

    def is_paused(self) -> bool:
        """Return True when a manual-override pause window is in effect."""
        paused_until = self._runtime.paused_until_ts
        if paused_until is None:
            return False
        return time.monotonic() < paused_until

    def is_settling(self, inside_temperature: float) -> bool:
        """Return True while inside_temperature has not refreshed since the last write."""
        at_write = self._runtime.zone_fetch_at_last_write
        if at_write is None:
            return False

        last_seen = self._runtime.inside_temp_at_last_write
        last_ts = self._runtime.last_offset_write_ts
        # An equal reading long after the write is a coincidence, not a stale value.
        if (
            last_seen is not None
            and last_ts is not None
            and time.monotonic() - last_ts < SVC_OFFSET_SETTLE_MAX
            and abs(inside_temperature - last_seen) < SVC_OFFSET_TRV_EPSILON
        ):
            return True

        current = self._coordinator.last_zone_fetch_ts()
        if current is None:
            return False
        return not fresher_than(current, at_write)

    def is_quiet_hours(self) -> bool:
        """Return True outside the configured day window, reusing Smart Polling's hours rather than a dedicated setting."""
        return not is_daytime(self._coordinator.config_manager)

    def on_external_offset_write(self) -> None:
        """Pause sync for one rate-limit window after an external offset write."""
        self._runtime.paused_until_ts = time.monotonic() + _EXTERNAL_WRITE_PAUSE
        _LOGGER.info(
            "Offset Sync: zone %s paused for %ss after manual offset write, "
            "will resume sync once the pause window expires",
            self._zone_id, int(_EXTERNAL_WRITE_PAUSE),
        )

    def _read_cached_offset(self) -> float:
        offsets_data = self._coordinator.data.get("offsets", {}) if self._coordinator.data else {}
        if isinstance(offsets_data, dict):
            cached_offset = offsets_data.get(self._zone_id)
            if cached_offset is not None:
                try:
                    return float(cached_offset)
                except (ValueError, TypeError):
                    pass
        return 0.0

    async def async_evaluate(self) -> None:
        """Run one evaluation: read inputs, calculate, threshold, rate-limit, write."""
        if self._runtime.deactivated:
            return

        trigger = self._last_trigger
        self._last_trigger = "poll"

        from .climate_helpers import read_external_sensor
        from .helpers import get_zone_state_for_control, is_reading_withheld

        zone_data = get_zone_state_for_control(self._coordinator, self._zone_id)
        if zone_data is None:
            if self._coordinator.last_zone_fetch_ts() is None:
                if not self._awaiting_fetch_logged:
                    self._awaiting_fetch_logged = True
                    _LOGGER.info(
                        "Offset Sync: zone %s is waiting for the first zone update from Tado "
                        "after the restart before it writes an offset",
                        self._zone_id,
                    )
                self._log_decision(trigger, outcome="skip_no_fetch_yet")
            else:
                self._log_decision(trigger, outcome="skip_no_zone_data")
            return
        self._awaiting_fetch_logged = False

        if self._offset_load_pending:
            if not self._coordinator.post_sync_allows(KIND_OFFSETS_FIRST_LOAD):
                # Belt and braces, since the write hold already stops writes at this quota; this keeps a guessed 0.0 offset out of the physics.
                if not self._first_load_wait_logged:
                    self._first_load_wait_logged = True
                    _LOGGER.debug("Offset Sync: zone %s first offset read waits for the quota", self._zone_id)
                self._log_decision(trigger, outcome="skip_first_load_pending")
                return
            self._first_load_wait_logged = False
            self._offset_load_pending = False
            await self._async_load_offset_from_api()

        if is_reading_withheld(self._coordinator.data, self._zone_id, "insideTemperature"):
            if not self._withheld_logged:
                self._withheld_logged = True
                _LOGGER.info(
                    "Offset Sync: zone %s room temperature has stopped updating because its main device has been offline for four hours or more, pausing until it updates again",
                    self._zone_id,
                )
            self._log_decision(trigger, outcome="skip_withheld")
            return
        self._withheld_logged = False

        try:
            inside_temperature = float(
                zone_data["sensorDataPoints"]["insideTemperature"]["celsius"],
            )
        except (KeyError, TypeError, ValueError):
            _LOGGER.warning(
                "Offset Sync: zone %s could not read TRV temperature from Tado, "
                "skipping this cycle, will retry on next poll",
                self._zone_id,
            )
            self._log_decision(trigger, outcome="skip_no_inside_temp")
            return

        zone_setting = zone_data.get("setting") or {}
        power = zone_setting.get("power", "OFF")
        target = (zone_setting.get("temperature") or {}).get("celsius")

        external_temp = read_external_sensor(
            self._hass, self._zcm, self._zone_id, "external_temp_sensor",
        )
        if external_temp is None:
            self._log_decision(
                trigger, outcome="skip_no_external",
                power=power, target=target, trv=inside_temperature,
            )
            return
        external_temp, external_span = self.add_external_sample(external_temp)

        # Physics and the write decision must use the same offset, so prefer last_written_offset and use the drift cache only before the first write.
        cached_offset = self._read_cached_offset()
        physics_offset = (
            self._runtime.last_written_offset
            if self._runtime.last_written_offset is not None
            else cached_offset
        )

        if self.is_paused():
            self._log_decision(
                trigger, outcome="skip_paused",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
            )
            return

        if self.is_sensor_warming_up():
            self._log_decision(
                trigger, outcome="skip_external_warmup",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
            )
            return

        if external_span > SVC_OFFSET_SENSOR_MAX_SPAN:
            self._log_decision(
                trigger, outcome="skip_external_unstable",
                power=power, target=target, ext=external_temp, span=external_span,
                trv=inside_temperature, current_offset=physics_offset,
            )
            return

        if self.is_far_from_target(target, inside_temperature, external_temp):
            self._log_decision(
                trigger, outcome="skip_far_from_target",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
            )
            return

        min_change = self._effective_min_change()
        # Never smaller than min_change, or should_write's threshold becomes unreachable.
        max_step = max(SVC_OFFSET_MAX_STEP, min_change)

        calc = self.calculate_desired_offset(
            inside_temperature, physics_offset, external_temp, max_step,
        )
        desired_offset = calc.value
        effective_current = physics_offset

        if not self.should_write(desired_offset, effective_current, min_change):
            self._log_decision(
                trigger, outcome="eval_no_write",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        if self.is_settling(inside_temperature):
            self._log_decision(
                trigger, outcome="skip_settling",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        if self.is_quiet_hours():
            self._log_decision(
                trigger, outcome="skip_quiet_hours",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        if self.is_rate_limited(round(abs(desired_offset - effective_current), 6)):
            self._log_decision(
                trigger, outcome="eval_rate_limited",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        if self._coordinator.is_cloud_backoff_active():
            self._log_decision(
                trigger, outcome="eval_backoff_held",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        # One write per device plus the readback; a held write leaves the offset alone until the next sensor change.
        if self._coordinator.is_quota_spend_held(len(self._get_zone_device_serials()) + 1):
            self._log_decision(
                trigger, outcome="eval_reserve_held",
                power=power, target=target, ext=external_temp,
                trv=inside_temperature, current_offset=physics_offset,
                last_written=self._runtime.last_written_offset,
                desired=desired_offset, min_change=min_change,
                clamp=calc.clamp_direction,
            )
            return

        self._log_decision(
            trigger, outcome="eval_write_attempt",
            power=power, target=target, ext=external_temp,
            trv=inside_temperature, current_offset=physics_offset,
            last_written=self._runtime.last_written_offset,
            desired=desired_offset, min_change=min_change,
            clamp=calc.clamp_direction,
        )

        try:
            await self._async_write_offset(
                desired_offset, inside_temperature, calc.clamp_direction,
            )
        except (TadoAuthError, TadoRateLimitError, TadoBlockedError) as e:
            from .error_dispatch import handle_background_write_error

            handle_background_write_error(
                e, self._coordinator.config_entry, self._hass,
                f"Offset Sync: zone {self._zone_id} write failed, "
                "starting recovery; will retry on next sensor change",
            )

    async def _async_write_offset(
        self, offset: float, inside_temperature: float, clamp_direction: str = "none",
    ) -> None:
        from .write_optimizer import DeviceOperation

        serials = self._get_zone_device_serials()
        if not serials:
            _LOGGER.warning(
                "Offset Sync: zone %s has no devices to write to, "
                "skipping offset update",
                self._zone_id,
            )
            return

        device_sync_queue = self._coordinator.device_sync_queue
        dones: list[asyncio.Future[bool]] = []
        operations: list[DeviceOperation] = []
        any_accepted = False
        no_answer: set[str] = set()

        for serial in serials:
            async def _do_write(s: str = serial, o: float = offset) -> bool:
                try:
                    return await self._api_client.set_device_offset(s, o, raise_network_errors=True)
                except (TimeoutError, aiohttp.ClientError):
                    no_answer.add(s)
                    return False

            operation = DeviceOperation(
                device_serial=serial,
                operation_name=f"offset_sync_{self._zone_id}",
                callback=_do_write,
                entity_id=f"offset_sync.zone_{self._zone_id}",
            )
            accepted, done = await device_sync_queue.enqueue(operation)
            if accepted:
                any_accepted = True
                dones.append(done)
                operations.append(operation)
            else:
                from .helpers import mask_serial

                _LOGGER.warning(
                    "Offset Sync: zone %s device %s write queue full, "
                    "dropping this update, will retry on next sensor change",
                    self._zone_id, mask_serial(serial),
                )

        if not any_accepted:
            _LOGGER.warning(
                "Offset Sync: zone %s could not queue offset write for any "
                "device, leaving offset unchanged, will retry on next "
                "sensor change",
                self._zone_id,
            )
            return

        results = await asyncio.gather(*dones, return_exceptions=False)
        readback: float | None = None
        if len(operations) < len(serials) or not all(results):
            # One recovery per batch: an N-TRV zone would otherwise fire it N times.
            typed_error = next((op.error for op in operations if op.error is not None), None)
            if typed_error is not None:
                from .error_dispatch import handle_background_write_error

                handle_background_write_error(
                    typed_error, self._coordinator.config_entry, self._hass,
                    f"Offset Sync: zone {self._zone_id} write refused, "
                    "starting recovery; will retry on next sensor change",
                )
            if len(no_answer) != len(serials):
                if no_answer:
                    _LOGGER.warning(
                        "Offset Sync: zone %s %d of %d valves got no answer from Tado "
                        "and the others answered, were refused or were dropped, "
                        "leaving offset unchanged, will retry on next sensor change",
                        self._zone_id, len(no_answer), len(serials),
                    )
                else:
                    _LOGGER.warning(
                        "Offset Sync: zone %s one or more device writes failed, "
                        "leaving offset unchanged, will retry on next sensor change",
                        self._zone_id,
                    )
                return
            _LOGGER.warning(
                "Offset Sync: zone %s device write got no answer from Tado, "
                "reading the offset back from every device of the zone",
                self._zone_id,
            )
            # Nobody answered, so each valve must report the offset itself before the zone counts as written.
            from .helpers import mask_serial

            for serial in serials:
                held = await self._api_client.get_device_offset(serial)
                if held is None or abs(held - offset) > 0.05:
                    _LOGGER.warning(
                        "Offset Sync: zone %s device %s reports %s after "
                        "writing %.1f°C, leaving cache unchanged, will "
                        "retry on next sensor change",
                        self._zone_id, mask_serial(serial),
                        "no offset" if held is None else f"{held:.1f}°C", offset,
                    )
                    return
                if readback is None:
                    readback = held

        if readback is None:
            readback = await self._api_client.get_device_offset(serials[0])
        if readback is None:
            _LOGGER.warning(
                "Offset Sync: zone %s could not read offset back from Tado "
                "after writing %.1f°C, leaving cache unchanged",
                self._zone_id, offset,
            )
            return

        if abs(readback - offset) > 0.05:
            _LOGGER.warning(
                "Offset Sync: zone %s wrote %.1f°C but Tado reports %.1f°C. "
                "Tado may have clamped or rejected the value. Leaving "
                "cache unchanged.",
                self._zone_id, offset, readback,
            )
            return

        self._runtime.last_written_offset = readback
        self._runtime.last_offset_write_ts = time.monotonic()
        self._runtime.zone_fetch_at_last_write = self._coordinator.zone_fetch_epoch_for_write()
        self._runtime.inside_temp_at_last_write = inside_temperature

        raw_offsets = self._coordinator.data_loader.get_cached("offsets")
        cached_offsets: dict[str, float] = (
            raw_offsets if isinstance(raw_offsets, dict) else {}
        )
        cached_offsets[self._zone_id] = readback
        self._coordinator.data_loader.update_cache("offsets", cached_offsets)
        if self._coordinator.data and isinstance(self._coordinator.data, dict):
            self._coordinator.data["offsets"] = cached_offsets

        raw_clamps = self._coordinator.data_loader.get_cached("offset_clamps")
        cached_clamps: dict[str, str] = (
            raw_clamps if isinstance(raw_clamps, dict) else {}
        )
        cached_clamps[self._zone_id] = clamp_direction
        self._coordinator.data_loader.update_cache("offset_clamps", cached_clamps)
        if self._coordinator.data and isinstance(self._coordinator.data, dict):
            self._coordinator.data["offset_clamps"] = cached_clamps

        await self.async_persist_state()

        if clamp_direction != "none":
            direction_desc = (
                f"above the +{DEVICE_OFFSET_MAX:g}°C maximum" if clamp_direction == "hit_max"
                else f"below the {DEVICE_OFFSET_MIN:g}°C minimum"
            )
            _LOGGER.warning(
                "Offset Sync: zone %s wrote offset %.1f°C, but the required "
                "correction was %s, the TRV's displayed temperature will "
                "still differ from the external sensor. Check for draughts, "
                "a cold external wall, or sensor placement.",
                self._zone_id, readback, direction_desc,
            )

        _LOGGER.debug(
            "Offset Sync: zone %s wrote offset %.1f°C to %d device(s) "
            "(Tado confirmed)",
            self._zone_id, readback, len(serials),
        )

    def _get_zone_device_serials(self) -> list[str]:
        zones_info = self._coordinator.data_loader.get_cached("zones_info")
        if not zones_info or not isinstance(zones_info, list):
            return []

        for zone in zones_info:
            if str(zone.get("id")) == self._zone_id:
                serials: list[str] = []
                for device in zone.get("devices") or []:
                    serial = device.get("shortSerialNo")
                    if serial:
                        serials.append(serial)
                return serials
        return []

    async def async_activate(self) -> None:
        """Load persisted state and subscribe to external sensor changes."""
        await self.async_load_state()

        proxy = SensorProxy(self._hass, self._coordinator)
        unsubs = subscribe_external_sensors(
            proxy,
            self._zone_id,
            self._on_external_sensor_change,
            include_humidity=False,
        )
        self._runtime.unsub_external_sensors = unsubs

        last = self._runtime.last_written_offset
        _LOGGER.info(
            "Offset Sync: zone %s controller activated (last offset=%s°C)",
            self._zone_id,
            f"{last:.1f}" if last is not None else "unknown",
        )

    def _stop(self) -> None:
        """Stop reacting: flag first so a late sensor event short-circuits, cancel before unsub so a pending debounce also sees it."""
        self._runtime.deactivated = True
        self._action_debouncer.cancel(f"offset_sync_{self._zone_id}")

        for unsub in self._runtime.unsub_external_sensors:
            unsub()
        self._runtime.unsub_external_sensors.clear()

    def adopt_predecessor(self, previous: OffsetSyncController) -> None:
        """Take over the write marks of the controller this one replaces, so its rate limit and settling still apply."""
        self._runtime.last_offset_write_ts = previous._runtime.last_offset_write_ts
        self._runtime.zone_fetch_at_last_write = previous._runtime.zone_fetch_at_last_write
        self._runtime.inside_temp_at_last_write = previous._runtime.inside_temp_at_last_write
        _LOGGER.debug(
            "Offset Sync: zone %s controller took over the previous controller's last write marks",
            self._zone_id,
        )

    def discard(self) -> None:
        """Stop without saving, for a controller that failed to start or whose zone id changed hands."""
        self._stop()
        self._runtime.discarded = True
        _LOGGER.debug(
            "Offset Sync: zone %s controller discarded without saving",
            self._zone_id,
        )

    async def async_deactivate(self) -> None:
        """Unsubscribe sensors and persist state without changing the device offset."""
        self._stop()

        await self.async_persist_state()

        last = self._runtime.last_written_offset
        _LOGGER.info(
            "Offset Sync: zone %s controller deactivated, offset preserved at %s°C",
            self._zone_id,
            f"{last:.1f}" if last is not None else "unknown",
        )

    async def async_persist_state(self) -> None:
        """Persist last_written_offset to zone config, leaving out the write timestamp because it is a monotonic-clock value."""
        if self._runtime.discarded:
            return
        state_dict: dict[str, float | None] = {
            "last_written_offset": self._runtime.last_written_offset,
        }
        await self._zcm.async_set_zone_value(
            self._zone_id, "offset_sync_state", state_dict,
        )

    async def async_load_state(self) -> None:
        """Restore persisted state on startup, falling back to a fresh API read."""
        config = self._zcm.get_zone_config(self._zone_id)
        raw = config.get("offset_sync_state")
        if not isinstance(raw, dict):
            _LOGGER.debug(
                "Offset Sync: zone %s has no persisted state, reading "
                "current offset from Tado",
                self._zone_id,
            )
            await self._async_load_offset_unless_waiting()
            return

        try:
            offset_raw = raw.get("last_written_offset")
            # The cast is inside the try so a non-numeric stored value falls back instead of leaking a string into runtime.
            self._runtime.last_written_offset = (
                float(offset_raw) if offset_raw is not None else None
            )
            _LOGGER.debug(
                "Offset Sync: zone %s restored last offset %s°C from storage",
                self._zone_id, self._runtime.last_written_offset,
            )
        except (ValueError, TypeError, KeyError):
            _LOGGER.warning(
                "Offset Sync: zone %s persisted state was unreadable, "
                "starting fresh",
                self._zone_id,
            )
            await self._async_load_offset_unless_waiting()

    async def _async_load_offset_unless_waiting(self) -> None:
        if self._coordinator.last_zone_fetch_ts() is None:
            self._offset_load_pending = True
            return
        if not self._coordinator.post_sync_allows(KIND_OFFSETS_FIRST_LOAD):
            # The next evaluation asks the same gate again and reads once the quota is back.
            self._offset_load_pending = True
            return
        await self._async_load_offset_from_api()

    async def _async_load_offset_from_api(self) -> None:
        serials = self._get_zone_device_serials()
        if not serials:
            return

        try:
            offset = await self._api_client.get_device_offset(serials[0])
            if offset is not None:
                self._runtime.last_written_offset = offset
                _LOGGER.debug(
                    "Offset Sync: zone %s loaded current offset %.1f°C from Tado",
                    self._zone_id, offset,
                )
        except (TadoAuthError, TadoRateLimitError, TadoBlockedError) as e:
            from .error_dispatch import handle_background_write_error

            handle_background_write_error(
                e, self._coordinator.config_entry, self._hass,
                f"Offset Sync: zone {self._zone_id} could not read offset, "
                "starting recovery; starting with offset 0.0°C",
            )
        except (TimeoutError, aiohttp.ClientError):
            _LOGGER.warning(
                "Offset Sync: zone %s could not read offset from Tado, "
                "starting with offset 0.0°C",
                self._zone_id, exc_info=True,
            )

    def _on_external_sensor_change(self, _event: Any) -> None:
        if self._runtime.deactivated:
            return
        self._last_trigger = "sensor"
        self._hass.async_create_task(
            self._action_debouncer.debounce(
                f"offset_sync_{self._zone_id}",
                self.async_evaluate,
                window=SMART_VALVE_DEBOUNCE_WINDOW,
            ),
        )

    def _effective_min_change(self) -> float:
        """Return the configured write threshold."""
        config = self._zcm.get_zone_config(self._zone_id)
        return float(config.get("svc_offset_min_change", SVC_OFFSET_MIN_CHANGE))

    def _trv_temperatures(self) -> tuple[float | None, float | None]:
        """Return the cloud reading and an estimate before offset correction, in Celsius."""
        from .helpers import get_zone_state_for_control, is_reading_withheld

        zone = get_zone_state_for_control(self._coordinator, self._zone_id)
        if not zone or is_reading_withheld(self._coordinator.data, self._zone_id, "insideTemperature"):
            return None, None
        try:
            reported = float(zone["sensorDataPoints"]["insideTemperature"]["celsius"])
        except (KeyError, TypeError, ValueError):
            return None, None
        offset = self._runtime.last_written_offset
        # A new offset and an old temperature do not form a valid pair.
        if offset is None or self._offset_load_pending or self.is_paused() or self.is_settling(reported):
            return reported, None
        return reported, round(reported - offset, 2)

    def get_attributes(self) -> dict[str, Any]:
        """Return attributes for the climate entity's extra_state_attributes."""
        # Nothing is written before a real zone fetch, so a restored controller is not reported as active yet.
        active = (
            not self._runtime.deactivated
            and not self.is_paused()
            and self._coordinator.last_zone_fetch_ts() is not None
        )
        reported, raw = self._trv_temperatures()
        return {
            "trv_reported_temperature": reported,
            "trv_raw_temperature": raw,
            "offset_sync_min_change": self._effective_min_change(),
            "offset_sync_max_step": max(SVC_OFFSET_MAX_STEP, self._effective_min_change()),
            "offset_sync_interval_s": SVC_OFFSET_SLOW_INTERVAL,
            "offset_sync_fast_change": SVC_OFFSET_FAST_CHANGE,
            "valve_control_active": active,
            "valve_control_mode": "offset_sync",
        }
