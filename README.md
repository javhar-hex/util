# javhar-util

Small, general-purpose Python utilities. The base package has no third-party runtime
dependencies.

## Immutable collections

`ZVec`, `ZSet` and `ZMap` are immutable, hashable counterparts to `list`, `set` and
`dict`. They are deeply immutable (construction fails if any element is unhashable),
cache their hash at construction, and follow the read-only interface of their mutable
counterparts.

```python
from javhar_util.immutables import ZMap, ZSet, ZVec

ranks = ZVec([3, 1, 2])
seen = ZSet(["a", "b"])
scores = ZMap({"a": 1, "b": 2})

cache = {ranks: "hashable, so usable as a key"}
```

See the docstring of `javhar_util.immutables` for the motivation and the alternatives
considered.

## Ordering

- `javhar_util.dtypes.supports_less_than`: `SupportsLessThan`, a protocol for types
  that can be compared with `<`.
- `javhar_util.dtypes.interval`: `Interval`, a closed range [min, max] over any orderable
  type.
- `javhar_util.stats.arg_min_max`: `ArgMinMaxBuilder` collects (item, value) pairs and
  builds an `ArgMinMax` holding every item tied for the minimum and for the maximum.

## Scalars

`javhar_util.dtypes.scalars`: immutable value types that each wrap one `float`.

- `U01`: a number in [0, 1], checked at construction.
- `Duration` and `Length`: quantities built from a value and a unit.
- `Floatable`: the protocol they share, for containers that store values as raw floats
  and rebuild them later.

```python
from javhar_util.dtypes.scalars.duration import HOURS, MINUTES, Duration

Duration.of(90, MINUTES) < Duration.of(2, HOURS)  # True
Duration.of(90, MINUTES).hours_minutes  # "1:30"
```

## Bit masks

`javhar_util.dtypes.bitmask`: `BitMask`, an immutable set of small non-negative integers
stored as the bits of an int, plus raw-int helpers for hot loops.

## Graphs

`javhar_util.graphs`: immutable digraphs (`DiGraph`, built with `DiGraphBuilder`), their
strong and weak components, topological order (`Topology`), transitive reduction,
condensation, and hypergraphs (`HyperGraph`, `HyperEdge`).

## Installation

```
pip install "javhar-util @ git+https://github.com/javhar-hex/util"
```

Requires Python 3.12 or later. For connected components and condensation
(`graphs.components` and `graphs.condensation`), install the `graphs` extra
to include NumPy and SciPy. Other graph modules work with the base package.

```
pip install "javhar-util[graphs] @ git+https://github.com/javhar-hex/util"
```

## Development

```
pip install -e ".[graphs,dev]"
pytest
mypy src tests
ruff check && ruff format --check
```

## Licence

Apache License 2.0; see `LICENSE`.
