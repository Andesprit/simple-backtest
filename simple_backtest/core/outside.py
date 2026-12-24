"""Find prices and models a strategy brings along instead of reading the table it is given."""

import dis
from collections import deque
from collections.abc import Callable
from functools import lru_cache, partial
from sysconfig import get_paths
from types import CodeType, FunctionType, MethodType, ModuleType
from typing import Any

import numpy as np
import pandas as pd

from simple_backtest.strategy.base import Strategy

FEW = 20  # shorter lists are settings, not a price history
ENGINE_OWNED = {"_portfolio_state", "rng", "_brought"}
LIBRARIES = tuple(
    {path for name, path in get_paths().items() if name in ("stdlib", "platstdlib", "purelib")}
)


@lru_cache(maxsize=4096)
def _names(code: CodeType) -> tuple[frozenset[str], frozenset[str]]:
    """Return the outside names a function loads and the attributes it asks for."""
    loaded, asked = set(), set()
    for step in dis.get_instructions(code):
        if step.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            loaded.add(step.argval)
        elif step.opname in ("LOAD_ATTR", "LOAD_METHOD"):
            asked.add(step.argval)
        elif isinstance(step.argval, CodeType):  # a function written inside this one
            inner = _names(step.argval)
            loaded |= inner[0]
            asked |= inner[1]
    return frozenset(loaded), frozenset(asked)


def _is_history(value: Any, rows: int, last: pd.Timestamp | None) -> bool:
    """Return whether a value can hold more days than the strategy was shown."""
    if isinstance(value, (pd.Series, pd.DataFrame)):
        if isinstance(value.index, pd.DatetimeIndex) and len(value) > 1:
            if last is None:
                return True
            newest = value.index.max()
            return (newest.tz is None) != (last.tz is None) or newest > last
        return len(value) > max(FEW, rows)
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, (np.ndarray, list, tuple, deque)):
        return False
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return False
    if len(value) <= max(FEW, rows):
        return False
    if isinstance(value, np.ndarray) and value.ndim > 1:
        return value.dtype.kind in "biuf"
    if not all(isinstance(item, (int, float, np.number, np.bool_)) for item in value):
        return False
    # A rising list, such as every window from 2 to 200, is a list of settings.
    return not bool((np.diff(np.asarray(value, dtype=float)) > 0).all())


def _is_trained(value: Any) -> bool:
    """Return whether a model was fitted already; scikit-learn marks it with a trailing underscore."""
    return hasattr(type(value), "fit") and any(
        name.endswith("_") and not name.startswith("_") for name in getattr(value, "__dict__", {})
    )


def brought_along(
    start: Any, rows: int = 0, last: pd.Timestamp | None = None, *, trained_only: bool = False
) -> list[str]:
    """Name every price history, trained model, and data file that ``start`` can read by itself.

    :param start: Strategy or function to look through
    :param rows: Number of rows it was shown; shorter lists cannot hold later prices
    :param last: Date of the last row it was shown; tables that end there hold nothing later
    :param trained_only: Look for trained models only
    """
    found: dict[str, None] = {}
    seen: set[int] = set()

    def look(name: str, value: Any, depth: int) -> None:
        if value is None or isinstance(value, (str, bytes, int, float, pd.Index)):
            return
        if id(value) in seen or depth > 4:
            return
        seen.add(id(value))
        if isinstance(value, (staticmethod, classmethod, MethodType)):
            value = value.__func__
        elif isinstance(value, property):
            value = value.fget
        if isinstance(value, FunctionType):
            look_in_function(value, depth)
        elif isinstance(value, partial):
            for part in (value.func, *value.args, *value.keywords.values()):
                look(name, part, depth + 1)
        elif _is_trained(value):
            found[name] = None
        elif _is_history(value, rows, last):
            if not trained_only:
                found[name] = None
        elif isinstance(value, dict):
            for key, part in list(value.items())[:FEW]:
                look(f"{name}[{key!r}]", part, depth + 1)
        elif isinstance(value, (list, tuple)):
            for part in value[:FEW]:
                look(name, part, depth + 1)
        elif isinstance(value, type):
            look_in_class(value, depth)
        elif not isinstance(value, (ModuleType, pd.Series, pd.DataFrame, np.ndarray)):
            for key, part in list(getattr(value, "__dict__", {}).items()):
                if key not in ENGINE_OWNED:
                    look(f"{name}.{key}", part, depth + 1)
            look_in_class(type(value), depth)

    def look_in_class(kind: type, depth: int) -> None:
        for base in kind.__mro__:
            if _is_own(base):
                for key, part in list(vars(base).items()):
                    if not key.startswith("__") or key in ("__init__", "__call__"):
                        look(f"{base.__name__}.{key}", part, depth + 1)

    def look_in_function(function: Callable, depth: int) -> None:
        code = function.__code__
        if code.co_filename.startswith(LIBRARIES) or not _is_own(function):
            return
        loaded, asked = _names(code)
        for name, cell in zip(code.co_freevars, function.__closure__ or ()):
            try:
                look(name, cell.cell_contents, depth + 1)
            except ValueError:  # an empty cell
                continue
        for part in (*(function.__defaults__ or ()), *(function.__kwdefaults__ or {}).values()):
            look(f"a default value of {function.__name__}()", part, depth + 1)
        for name in loaded:
            value = function.__globals__.get(name)
            if isinstance(value, ModuleType) and _is_own(value):
                for key in asked & vars(value).keys():
                    look(f"{name}.{key}", getattr(value, key), depth + 1)
            else:
                look(name, value, depth + 1)
        if not trained_only:
            for name in loaded | asked:
                if name.startswith("read_") or name in ("load", "download"):
                    found[f"{name}()"] = None

    look("self", start, 0)
    return [name.removeprefix("self.") for name in found]


def _is_own(thing: Any) -> bool:
    """Return whether the user wrote it, as opposed to this library or an installed one."""
    module = str(getattr(thing, "__module__", None) or getattr(thing, "__name__", ""))
    if module.split(".")[0] in ("simple_backtest", "builtins", "numpy", "pandas"):
        return False
    if isinstance(thing, ModuleType):
        place = getattr(thing, "__file__", None) or LIBRARIES[0]
        return not place.startswith(LIBRARIES)
    return not issubclass(Strategy, thing) if isinstance(thing, type) else True
