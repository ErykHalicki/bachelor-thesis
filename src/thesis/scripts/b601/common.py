"""Shared scaffolding for the b601 Python entry points (gravity_compensation.py,
temperatures.py), the Python counterpart to common.sh.

The session-generic pieces (milestone printing, prompts, graceful Ctrl-C) live in
thesis.utils.session, shared with the lerobot eval backend, and are re-exported here so
the b601 scripts keep one import surface, as is homing (thesis.utils.homing, which the lerobot
eval backend also uses). What stays here is b601 console output: torque and temperature tables.
"""

from __future__ import annotations

from lerobot.robots.rebot_b601_follower import RebotB601Follower

from thesis.utils.homing import Homing, start_homing  # noqa: F401 - re-exported for the b601 scripts
from thesis.utils.session import (  # noqa: F401 - re-exported for the b601 scripts
    BLUE,
    CYAN,
    GREEN,
    MAGENTA,
    RESET_COLOR,
    YELLOW,
    announce,
    confirm,
    confirm_phrase,
    flush_pending_stdin,
    install_graceful_sigint_handler,
    prompt,
    quiet_console_logging,
)


def format_row(label: str, values) -> str:
    return f"{label:>12s}  " + "  ".join(f"{v:+8.3f}" for v in values)


def format_text_row(label: str, values) -> str:
    """format_row's columns for values that are already text, so the
    temperature table lines up with the torque table above it."""
    return f"{label:>12s}  " + "  ".join(f"{v:>8s}" for v in values)


def format_eta(seconds: float | None) -> str:
    """A time-to-overheat estimate as HH:MM:SS, or "-" where there is none:
    too little history yet, or a motor that is steady or cooling."""
    if seconds is None:
        return "-"
    total = max(0, int(round(seconds)))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def print_temperature_table(robot: RebotB601Follower, elapsed: float) -> None:
    """Both temperatures of every motor and how long the follower process
    reckons each has before it trips temp_max_c.

    The estimates are the follower's own, not recomputed here, so what this
    prints is what the thermal protection is actually acting on.
    """
    temps = robot.motor_temperatures()
    etas = robot.motor_overheat_etas()
    names = robot.motor_names
    print(f"\n[temp] t={format_eta(elapsed)}")
    print(format_text_row("motor", [str(i + 1) for i in range(len(names))]))
    print(format_text_row("mosfet", [f"{temps[n]['mosfet']:.0f}C" for n in names]))
    print(format_text_row("rotor", [f"{temps[n]['rotor']:.0f}C" for n in names]))
    print(format_text_row("overheat", [format_eta(etas[n]) for n in names]))
