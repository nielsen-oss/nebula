"""Pipeline Intermediate Representation (IR) nodes.

The IR is a tree of nodes representing the pipeline structure.
Once built, it can be traversed by different visitors:
- Executor: runs the pipeline
- Printer: outputs to terminal
- GraphvizRenderer: creates visual diagram

Design decisions:
- Nodes are dataclasses for clarity and immutability intent
- Each node has a unique ID based on content hash + position
- Parent references enable restart/checkpoint functionality
- Metadata dict allows extensibility without changing signatures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Callable, Literal

from nebula.auxiliaries import truncate_long_string
from nebula.pipelines.pipe_aux import get_transformer_name

if TYPE_CHECKING:  # pragma: no cover
    from nebula.base import LazyWrapper, Transformer

__all__ = [
    "NodeType",
    "PipelineNode",
    "TransformerNode",
    "FunctionNode",
    "StorageNode",
    "ConversionNode",
    "ForkNode",
    "MergeNode",
    "SequenceNode",
    "InputNode",
    "OutputNode",
]


class NodeType(Enum):
    """Enumeration of all node types in the IR."""

    INPUT = auto()
    OUTPUT = auto()
    TRANSFORMER = auto()
    FUNCTION = auto()
    STORAGE = auto()
    CONVERSION = auto()
    FORK = auto()
    MERGE = auto()
    SEQUENCE = auto()


@dataclass
class PipelineNode:
    """Base node in pipeline IR.

    Attributes:
        id: Unique, stable identifier (content hash + position).
        node_type: Type discriminator for visitor dispatch.
        position: Path in tree, e.g., (0, 'splits', 'low', 2).
        metadata: Extensible dict for name, description, rendering hints.
        children: Forward edges to child nodes.
        parent: Backward edge to parent (enables restart navigation).
    """

    id: str = ""
    node_type: NodeType = NodeType.SEQUENCE
    position: tuple[int | str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    children: list[PipelineNode] = field(default_factory=list)
    parent: PipelineNode | None = field(default=None, repr=False)

    def walk(self):
        """Depth-first traversal yielding all nodes."""
        yield self
        for child in self.children:
            yield from child.walk()

    def find_by_id(self, node_id: str) -> PipelineNode | None:
        """Find a node by its ID."""
        for node in self.walk():
            if node.id == node_id:
                return node
        return None


@dataclass
class InputNode(PipelineNode):
    """Represents the input DataFrame entry point."""

    name: str = "DF input"

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.INPUT
        if not self.metadata.get("name"):
            self.metadata["name"] = self.name


@dataclass
class OutputNode(PipelineNode):
    """Represents the output DataFrame exit point."""

    name: str = "DF output"

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.OUTPUT
        if not self.metadata.get("name"):
            self.metadata["name"] = self.name


@dataclass
class TransformerNode(PipelineNode):
    """Wraps a Transformer or LazyWrapper instance.

    Attributes:
        transformer: The actual Transformer or LazyWrapper instance.
        description: Optional user-provided description.
    """

    transformer: Transformer | LazyWrapper | None = None
    description: str | None = None
    params_for_print: str | None = None

    def __post_init__(self):
        """Add the description to the transformer."""
        self.node_type = NodeType.TRANSFORMER
        if self.description:
            self.metadata["description"] = self.description

    @property
    def transformer_name(self) -> str:
        """Get the transformer class name."""
        if self.transformer is None:  # pragma: no cover
            return "Unknown"
        # Handle LazyWrapper
        if hasattr(self.transformer, "trf"):
            return f"(Lazy) {self.transformer.trf.__name__}"
        return self.transformer.__class__.__name__

    def get_params_for_print(self, max_param_length: int):
        """Get the params for print to terminal."""
        if self.params_for_print is None:
            self.params_for_print = get_transformer_name(self.transformer, show_params=True, max_len=max_param_length)
        return self.params_for_print


@dataclass
class FunctionNode(PipelineNode):
    """Wraps a bare Python function as a transformer.

    Supports four call signatures:
    1. func(df) -> df
    2. func(df, *args) -> df
    3. func(df, *args, **kwargs) -> df
    4. func(df, *args, **kwargs, description: str) -> df

    Attributes:
        func: The callable function.
        args: Positional arguments (after df).
        kwargs: Keyword arguments.
    """

    func: Callable | None = None
    args: tuple = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    params_for_print: str | None = None

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.FUNCTION

    @property
    def func_name(self) -> str:
        """Get the function name."""
        if self.func is None:  # pragma: no cover
            return "Unknown"
        return getattr(self.func, "__name__", str(self.func))

    def get_params_for_print(self, max_param_length: int):
        """Get the params to print to terminal."""
        if self.params_for_print is None:
            params_parts = []
            if self.args:
                params_parts.append(f"ARGS={self.args}")
            if self.kwargs:
                params_parts.append(f"KWARGS={self.kwargs}")
            params_str = ", ".join(params_parts)
            self.params_for_print = truncate_long_string(params_str, max_param_length)
        return self.params_for_print


@dataclass
class StorageNode(PipelineNode):
    """Storage operations: store, load, debug toggle, clear.

    Operations:
    - 'store': Save df to nebula_storage with key
    - 'store_debug': Save df only if debug mode is active
    - 'load': Replace df with one from storage
    - 'toggle_debug': Enable/disable debug storage mode
    - 'clear': Clear all storage, or remove the given keys
    - 'clear_except': Clear all storage except for the given keys

    Attributes:
        operation: The storage operation type.
        key: Storage key (for store/load operations).
        debug_value: True/False for toggle_debug operation.
        keys: Keys for clear/clear_except operations (str or iterable).
    """

    operation: Literal["store", "store_debug", "load", "toggle_debug", "clear", "clear_except"] = "store"
    key: str = ""
    debug_value: bool | None = None
    keys: Any = None

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.STORAGE

    @property
    def display_message(self) -> str:
        """Human-readable description of the operation."""
        if self.operation == "store":
            return f'Store df with key "{self.key}"'
        elif self.operation == "store_debug":
            return f'Store df (debug) with key "{self.key}"'
        elif self.operation == "load":
            return f'Load df from key "{self.key}"'
        elif self.operation == "toggle_debug":
            action = "Activate" if self.debug_value else "Deactivate"
            return f"{action} storage debug mode"
        elif self.operation == "clear":
            if self.keys is None:
                return "Clear all storage"
            return f"Clear storage keys: {self.keys}"
        elif self.operation == "clear_except":
            return f"Clear storage except keys: {self.keys}"
        return f"Unknown operation: {self.operation}"  # pragma: no cover


@dataclass
class ConversionNode(PipelineNode):
    """DataFrame format conversion operations.

    Operations:
    - 'to_native': Convert Narwhals DataFrame to native (pandas/polars/spark)
    - 'from_native': Convert native DataFrame to Narwhals

    These are safe operations that are no-ops if the dataframe is already
    in the target format.

    Attributes:
        operation: The conversion operation type.
    """

    operation: Literal["to_native", "from_native", "collect", "to_lazy"] = "to_native"

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.CONVERSION

    @property
    def display_message(self) -> str:
        """Human-readable description of the operation."""
        if self.operation == "to_native":
            return "Convert to native DataFrame"
        elif self.operation == "from_native":
            return "Convert to Narwhals DataFrame"
        elif self.operation == "collect":
            return "Collect lazy frame into eager DataFrame (Polars only)"
        elif self.operation == "to_lazy":
            return "Convert eager DataFrame to lazy frame (Polars only)"
        return f"Unknown operation: {self.operation}"  # pragma: no cover


@dataclass
class ForkNode(PipelineNode):
    """Represents a point where the pipeline splits into branches.

    Fork types:
    - 'split': DataFrame split by user function into named subsets
    - 'branch': Secondary pipeline from primary or stored df
    - 'apply_to_rows': Filter rows, apply transforms, merge back

    Attributes:
        fork_type: The type of fork operation.
        config: Fork-specific configuration (condition, storage key, etc.).
        branches: Named branches, each containing a list of nodes.
        otherwise: Optional pipeline for non-matching rows.
        split_function: For 'split' type, the function that splits df.
    """

    fork_type: Literal["split", "branch", "apply_to_rows"] = "split"
    config: dict[str, Any] = field(default_factory=dict)
    branches: dict[str, list[PipelineNode]] = field(default_factory=dict)
    otherwise: list[PipelineNode] | None = None
    split_function: Callable | None = None

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.FORK

    def walk(self):
        """Depth-first traversal yielding this fork and everything inside it.

        A fork holds its sub-pipelines in 'branches'/'otherwise' rather than in
        'children' (the branches are keyed and are assigned after construction),
        so the inherited walk() would report a fork as a leaf and hide every
        node inside it from get_node_ids() and find_node().
        """
        yield self
        for branch_steps in self.branches.values():
            for child in branch_steps:
                yield from child.walk()
        for child in self.otherwise or ():
            yield from child.walk()


@dataclass
class MergeNode(PipelineNode):
    """Merge point after a fork - combines branch results.

    Merge types:
    - 'append': Vertical concatenation (union by name)
    - 'join': SQL-style join with on/how parameters
    - 'dead-end': No merge, branch result is discarded

    Attributes:
        merge_type: How to combine the branches.
        config: Merge-specific config (join keys, allow_missing_cols, etc.).
    """

    merge_type: Literal["append", "join", "dead-end"] = "append"
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.MERGE


@dataclass
class SequenceNode(PipelineNode):
    """A linear sequence of nodes.

    This simplifies the IR for the common case of sequential transformers.
    The steps are also stored in children for uniform traversal.

    Attributes:
        steps: Ordered list of nodes to execute sequentially.
        name: Optional pipeline name for display.
    """

    steps: list[PipelineNode] = field(default_factory=list)
    name: str | None = None

    def __post_init__(self):  # noqa: D105
        self.node_type = NodeType.SEQUENCE
        # Steps are also children for uniform traversal
        self.children = self.steps
        if self.name:
            self.metadata["name"] = self.name

    def add_step(self, node: PipelineNode) -> None:
        """Add a step to the sequence."""
        node.parent = self
        self.steps.append(node)
        self.children = self.steps  # Keep in sync
