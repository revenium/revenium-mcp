"""The ``arguments`` keys a tools_decomposed module reads, found by walking its source.

FastMCP refuses an argument the registered closure does not declare, so a key a
handler reads under an undeclared name can never arrive (BACK-6960). The suites
that compare a handler's reads with its tool's registered signature use this walk,
and ``tests/unit/test_helpers_argument_reads.py`` pins each read shape it sees.

The walk is a test heuristic, not a data-flow analysis. It follows the read
shapes its tests pin and nothing else; a key that reaches ``arguments`` any
other way is not counted, and nothing reports the miss. The shapes known to
be missed, which is not a complete list:

- annotated (``key: str = ...``), augmented (``key += ...``), chained
  (``a = b = ...``) and tuple-unpacking (``a, b = ...``) assignments, walrus
  (``:=``) and ``with ... as`` targets; an annotated or augmented assignment
  also leaves the name's earlier keys in place;
- a conditional or boolean expression (``A if flag else B``, ``a or B``), a
  ``match`` statement (only the last arm's binding survives), an attribute
  (``self.KEY``), or a value looked up in a mapping (``MAP.get(name)``) or
  returned by any other call;
- a loop target over anything but a constant collection or a local copy of
  one, which holds no key; a tuple target (``for name, field in ...``) is
  followed only over a module constant named directly, not over a literal
  of tuples or a local copy of one;
- a name rebound inside a nested statement of a ``try`` body: a handler sees
  only the state after each top-level statement;
- a key reaching a helper only through a collection passed as an argument,
  such as the ``extra`` maps of ``_build_enforcement_event_filters``;
- a helper's key the call site does not pass: a key parameter left to its
  default, a helper that hands its key on to another helper, and a helper
  defined in a different module from its caller;
- the value side of ``for key, value in MAP.items()``, of which only the
  key is bound;
- two key-reading helpers with the same name in one module (same-named
  methods on two classes): the later definition is the one consulted.
"""

import ast
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Set, Tuple, Union

ARGUMENTS = "arguments"

_COLLECTION_CALLS = ("tuple", "list", "sorted", "set", "frozenset", "dict")
_TOOLS_PACKAGE = "src.revenium_mcp_server.tools_decomposed."


def is_the_arguments(expr: Optional[ast.AST]) -> bool:
    return isinstance(expr, ast.Name) and expr.id == ARGUMENTS


def key_read_from_the_arguments(node: ast.AST) -> Optional[ast.expr]:
    """The key expression one AST node reads out of ``arguments``, if it reads one."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and is_the_arguments(node.func.value)
        and node.args
    ):
        return node.args[0]
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and is_the_arguments(node.value):
        return node.slice
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.In)
        and is_the_arguments(node.comparators[0])
    ):
        return node.left
    return None


Bindings = Dict[str, Set[str]]


def _union(*states: Bindings) -> Bindings:
    merged: Bindings = {}
    for state in states:
        for name, keys in state.items():
            merged[name] = merged.get(name, set()) | keys
    return merged


def _replace(bindings: Bindings, state: Bindings) -> None:
    bindings.clear()
    bindings.update(state)


@dataclass(frozen=True)
class _KeyReader:
    """A function that reads out of ``arguments`` the keys its caller hands it."""

    positional: Tuple[str, ...]
    key_parameters: FrozenSet[str]
    is_method: bool

    def bound_at(self, call: ast.Call) -> Dict[str, ast.expr]:
        bound_by_position = self.positional
        if self.is_method and isinstance(call.func, ast.Attribute):
            bound_by_position = bound_by_position[1:]
        bound = dict(zip(bound_by_position, call.args))
        bound.update({keyword.arg: keyword.value for keyword in call.keywords if keyword.arg})
        return bound


class ArgumentReads:
    """The ``arguments`` keys one module's source reads.

    A key is read as a literal; through a constant-named string the module
    defines or imports, or a local name bound to one; through a loop variable
    over a constant collection or a local copy of one, a tuple target over a
    constant collection of tuples taking the strings at each name's position;
    or by a helper handed the key, such as ``_text_argument(arguments,
    "since")``, positionally or by keyword, one key or several. A name bound
    differently on the arms of an ``if``, across the passes of a loop or along
    the top-level statements of a ``try`` carries every key it may hold where
    it is read.
    """

    def __init__(self, source: str, namespace: Mapping[str, Any]):
        self._namespace = namespace
        self._tree = ast.parse(source)
        self._readers = self._helpers_that_read_the_keys_they_are_handed()

    @classmethod
    def of_module(cls, module_name: str) -> "ArgumentReads":
        module = importlib.import_module(_TOOLS_PACKAGE + module_name.removesuffix(".py"))
        return cls(Path(module.__file__).read_text(), vars(module))

    def names(self) -> Set[str]:
        names: Set[str] = set()
        self._collect(self._tree, {}, names)
        return names

    def _collect(self, node: ast.AST, bindings: Bindings, names: Set[str]) -> None:
        names |= self._read_by(node, bindings)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings = {}
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self._collect(node.value, bindings, names)
            self._bind_assignment(node.targets[0].id, node.value, bindings)
            return
        elif isinstance(node, ast.If):
            self._collect(node.test, bindings, names)
            arms = (self._walked(node.body, bindings, names), self._walked(node.orelse, bindings, names))
            _replace(bindings, _union(*arms))
            return
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            self._collect_loop(node, bindings, names)
            return
        elif isinstance(node, (ast.Try, ast.TryStar)):
            self._collect_try(node, bindings, names)
            return
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = dict(bindings)
            for generator in node.generators:
                self._collect(generator.iter, inner, names)
                inner.update(self._bind(generator.target, generator.iter, inner))
                for condition in generator.ifs:
                    self._collect(condition, inner, names)
            parts = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
            for part in parts:
                self._collect(part, inner, names)
            return
        for child in ast.iter_child_nodes(node):
            self._collect(child, bindings, names)

    def _walked(self, statements: List[ast.stmt], bindings: Bindings, names: Set[str]) -> Bindings:
        arm = dict(bindings)
        for statement in statements:
            self._collect(statement, arm, names)
        return arm

    def _collect_loop(self, loop: Union[ast.For, ast.AsyncFor, ast.While], bindings: Bindings, names: Set[str]) -> None:
        target: Bindings = {}
        if not isinstance(loop, ast.While):
            self._collect(loop.iter, bindings, names)
            target = self._bind(loop.target, loop.iter, bindings)
        entry = dict(bindings)
        while True:
            if isinstance(loop, ast.While):
                self._collect(loop.test, entry, names)
            widened = _union(entry, self._walked(loop.body, {**entry, **target}, names))
            if widened == entry:
                break
            entry = widened
        _replace(bindings, _union(entry, self._walked(loop.orelse, entry, names)))

    def _collect_try(self, node: Union[ast.Try, ast.TryStar], bindings: Bindings, names: Set[str]) -> None:
        completed = dict(bindings)
        raised = dict(bindings)
        for statement in node.body:
            self._collect(statement, completed, names)
            raised = _union(raised, completed)
        arms = [self._walked(node.orelse, completed, names)]
        arms += [self._walked([handler], raised, names) for handler in node.handlers]
        _replace(bindings, self._walked(node.finalbody, _union(raised, *arms), names))

    def _bind_assignment(self, name: str, value: ast.expr, bindings: Bindings) -> None:
        keys = self._strings_in(value, bindings) or self._strings(value, bindings)
        if keys:
            bindings[name] = keys
        else:
            bindings.pop(name, None)

    def _read_by(self, node: ast.AST, bindings: Bindings) -> Set[str]:
        key = key_read_from_the_arguments(node)
        if key is not None:
            return self._strings(key, bindings)
        if isinstance(node, ast.Call):
            return self._read_by_a_helper(node, bindings)
        return set()

    def _read_by_a_helper(self, call: ast.Call, bindings: Bindings) -> Set[str]:
        called = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)
        reader = self._readers.get(called) if called else None
        if reader is None:
            return set()
        bound = reader.bound_at(call)
        if not is_the_arguments(bound.get(ARGUMENTS)):
            return set()
        return {
            name
            for parameter in reader.key_parameters
            if parameter in bound
            for name in self._strings(bound[parameter], bindings)
        }

    def _helpers_that_read_the_keys_they_are_handed(self) -> Dict[str, _KeyReader]:
        readers = {}
        for function in ast.walk(self._tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            positional = tuple(a.arg for a in function.args.posonlyargs + function.args.args)
            parameters = set(positional) | {a.arg for a in function.args.kwonlyargs}
            if ARGUMENTS not in parameters:
                continue
            key_parameters = frozenset(
                key.id
                for node in ast.walk(function)
                if isinstance(key := key_read_from_the_arguments(node), ast.Name) and key.id in parameters
            )
            if key_parameters:
                readers[function.name] = _KeyReader(
                    positional, key_parameters, positional[:1] in (("self",), ("cls",))
                )
        return readers

    def _bind(self, target: ast.expr, iterable: ast.expr, bindings: Bindings) -> Bindings:
        if isinstance(target, ast.Name):
            return {target.id: self._strings_in(iterable, bindings)}
        if not isinstance(target, ast.Tuple):
            return {}
        if (
            target.elts
            and isinstance(target.elts[0], ast.Name)
            and isinstance(iterable, ast.Call)
            and getattr(iterable.func, "attr", None) == "items"
        ):
            return {target.elts[0].id: self._strings_in(iterable, bindings)}
        return {
            element.id: self._strings_at(position, iterable)
            for position, element in enumerate(target.elts)
            if isinstance(element, ast.Name)
        }

    def _strings_at(self, position: int, iterable: ast.expr) -> Set[str]:
        if not (isinstance(iterable, ast.Name) and iterable.id.isupper()):
            return set()
        members = self._namespace.get(iterable.id)
        if not isinstance(members, (tuple, list, set, frozenset)):
            return set()
        return {
            member[position]
            for member in members
            if isinstance(member, (tuple, list)) and len(member) > position and isinstance(member[position], str)
        }

    def _strings(self, expr: ast.expr, bindings: Bindings) -> Set[str]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return {expr.value}
        if isinstance(expr, ast.Name):
            if expr.id in bindings:
                return bindings[expr.id]
            value = self._namespace.get(expr.id)
            if expr.id.isupper() and isinstance(value, str):
                return {value}
        return set()

    def _strings_in(self, expr: ast.expr, bindings: Bindings) -> Set[str]:
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return set().union(*(self._strings(element, bindings) for element in expr.elts))
        if isinstance(expr, ast.Call) and not expr.keywords:
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("items", "keys") and not expr.args:
                return self._strings_in(expr.func.value, bindings)
            if isinstance(expr.func, ast.Name) and expr.func.id in _COLLECTION_CALLS and len(expr.args) == 1:
                return self._strings_in(expr.args[0], bindings)
        if isinstance(expr, ast.Name):
            if expr.id in bindings:
                return bindings[expr.id]
            value = self._namespace.get(expr.id)
            if expr.id.isupper() and isinstance(value, (dict, tuple, list, set, frozenset)):
                return {item for item in value if isinstance(item, str)}
        return set()


def argument_names_read_in(*module_names: str) -> Set[str]:
    """Every ``arguments`` key the named tools_decomposed modules read."""
    names: Set[str] = set()
    for module_name in module_names:
        names |= ArgumentReads.of_module(module_name).names()
    return names
