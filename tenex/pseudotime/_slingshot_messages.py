"""Messages of the Slingshot curve stage.

This module only formats text from what the native curve stage returns: the group list
(``Result::groups``) and the break events (``Result::breaks``). It never derives the
groups itself.

A group may be given as an object with the attributes ``lineage_set`` and ``members``, as
a mapping with those keys, or as a pair ``(lineage_set, members)``. A member may be given
as an object with the attributes ``is_average`` and ``index``, as a mapping with those
keys, or as a pair ``(is_average, index)``. A break event may be given as an object with
the attributes ``iteration`` and ``group``, as a mapping, or as a pair
``(iteration, group)``. All indices are zero-based, as in the native result.
"""
from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

__all__ = [
    "NO_LABELS_MESSAGE",
    "join_lineage_numbers",
    "member_label",
    "break_message",
    "curve_messages",
    "groups_from_arrays",
]

NO_LABELS_MESSAGE = "No cluster labels were given, so all cells form one cluster."

_BREAK_TEMPLATE = (
    "The curves of {first} and {second} point in opposite directions at their shared start, "
    "so they are no longer forced to share it (allow_breaks=False keeps them together)."
)


def _field(value: Any, name: str, position: int) -> Any:
    """Field `name` of a mapping, a tuple or list (at `position`), or an object."""
    if isinstance(value, Mapping):
        return value[name]
    if isinstance(value, (tuple, list)):   # before attributes: tuples have an `index` method
        return value[position]
    return getattr(value, name)


def _lineage_set(group: Any) -> list[int]:
    return [int(v) for v in _field(group, "lineage_set", 0)]


def _members(group: Any) -> list[tuple[bool, int]]:
    return [_member(m) for m in _field(group, "members", 1)]


def _member(member: Any) -> tuple[bool, int]:
    return bool(_field(member, "is_average", 0)), int(_field(member, "index", 1))


def _event_group(event: Any) -> int:
    return int(_field(event, "group", 1))


def join_lineage_numbers(numbers: Iterable[int]) -> str:
    """One-based numbers written as ``1 and 2`` or ``1, 2 and 3``."""
    words = [str(int(v)) for v in numbers]
    if not words:
        raise ValueError("a lineage set must not be empty")
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]


def member_label(groups: Sequence[Any], member: Any) -> str:
    """Label of a group member: ``lineage <l+1>`` or ``the average of lineages <list>``."""
    is_average, index = _member(member)
    if is_average:
        numbers = [lineage + 1 for lineage in _lineage_set(groups[index])]
        return "the average of lineages " + join_lineage_numbers(numbers)
    return f"lineage {index + 1}"


def break_message(groups: Sequence[Any], group_index: int) -> str:
    """Message of a break event in group `group_index` (zero-based)."""
    members = _members(groups[int(group_index)])
    if len(members) < 2:
        raise ValueError("a group has at least two members")
    return _BREAK_TEMPLATE.format(first=member_label(groups, members[0]),
                                  second=member_label(groups, members[1]))


def curve_messages(groups: Sequence[Any], breaks: Iterable[Any], labels_omitted: bool = False) -> list[str]:
    """All messages of one fit, in order: the omitted-labels message (when the cluster
    labels were omitted), then one message per break event in event order."""
    messages = [NO_LABELS_MESSAGE] if labels_omitted else []
    messages.extend(break_message(groups, _event_group(event)) for event in breaks)
    return messages


def groups_from_arrays(group_sizes: Sequence[int], group_members: Sequence[Sequence[int]],
                       lineage_sets: Sequence[Sequence[int]]) -> list[dict]:
    """Groups as mappings from flat arrays: the member count of every group, the
    (0 = lineage or 1 = average, index) rows group by group, and the lineage set of every
    group as returned by the native stage."""
    if len(group_sizes) != len(lineage_sets):
        raise ValueError("one lineage set per group is required")
    groups, row = [], 0
    for size, lineage_set in zip(group_sizes, lineage_sets):
        size = int(size)
        rows = group_members[row:row + size]
        if len(rows) != size:
            raise ValueError("group_members has fewer rows than group_sizes requires")
        row += size
        groups.append({"lineage_set": [int(v) for v in lineage_set],
                       "members": [{"is_average": bool(int(kind)), "index": int(index)} for kind, index in rows]})
    if row != len(group_members):
        raise ValueError("group_members has more rows than group_sizes requires")
    return groups
