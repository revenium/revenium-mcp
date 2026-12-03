"""Each read shape ``ArgumentReads`` must see, so a blind spot fails here and not in production.

The suites that compare a handler's reads with the registered signature only
check the names the walk returns; a read the walk stops seeing would leave them
green while FastMCP refuses the argument, as it did for ``blocked_now_offset``
(BACK-6960).
"""

import textwrap

import pytest

from tests.unit._helpers_argument_reads import ArgumentReads, argument_names_read_in

OFFSET_CONSTANT = {"OFFSET": "blocked_now_offset"}
WINDOW_CONSTANT = {"WINDOW": ("since", "until")}
FIELD_MAP_CONSTANT = {"FIELD_MAP": {"since": "startDate", "until": "endDate"}}
FIELD_PAIRS_CONSTANT = {"FIELD_PAIRS": (("since", "startDate"), ("until", "endDate"))}

KEY_READER = """
def _text(arguments, name):
    return arguments.get(name)
"""


def _names_read(source, namespace=None):
    return ArgumentReads(textwrap.dedent(source), namespace or {}).names()


@pytest.mark.parametrize(
    "source",
    [
        'def handle(arguments):\n    return arguments.get("since")',
        'def handle(arguments):\n    return arguments["since"]',
        'def handle(arguments):\n    return "since" in arguments',
    ],
    ids=["get", "subscript", "membership"],
)
def test_a_literal_key_is_seen(source):
    assert _names_read(source) == {"since"}


@pytest.mark.parametrize(
    "source",
    [
        "def handle(arguments):\n    return arguments.get(OFFSET)",
        "def handle(arguments):\n    key = OFFSET\n    return arguments.get(key)",
        'def handle(arguments):\n    key = "blocked_now_offset"\n    return arguments.get(key)',
    ],
    ids=["constant", "local-copy-of-a-constant", "local-copy-of-a-literal"],
)
def test_a_key_named_by_a_constant_or_a_local_string_is_seen(source):
    assert _names_read(source, OFFSET_CONSTANT) == {"blocked_now_offset"}


@pytest.mark.parametrize(
    "source,namespace",
    [
        ("def handle(arguments):\n    for name in WINDOW:\n        arguments.get(name)", WINDOW_CONSTANT),
        ('def handle(arguments):\n    for name in ("since", "until"):\n        arguments.get(name)', {}),
        (
            "def handle(arguments):\n    names = list(WINDOW)\n    for name in names:\n        arguments.get(name)",
            WINDOW_CONSTANT,
        ),
        (
            "def handle(arguments):\n    for name, field in FIELD_MAP.items():\n        arguments.get(name)",
            FIELD_MAP_CONSTANT,
        ),
        (
            "def handle(arguments):\n    for name, field in FIELD_PAIRS:\n        arguments.get(name)",
            FIELD_PAIRS_CONSTANT,
        ),
        ("def handle(arguments):\n    return {name: arguments.get(name) for name in WINDOW}", WINDOW_CONSTANT),
    ],
    ids=["constant-tuple", "literal-tuple", "local-copy", "dict-items", "constant-pairs", "comprehension"],
)
def test_a_loop_variable_over_a_constant_collection_is_seen(source, namespace):
    assert _names_read(source, namespace) == {"since", "until"}


@pytest.mark.parametrize(
    "collection",
    ["[OFFSET]", "(OFFSET,)", '["blocked_now_offset"]'],
    ids=["constant-in-a-list", "constant-in-a-tuple", "literal-in-a-list"],
)
def test_a_param_fields_list_is_seen_where_its_names_are_read(collection):
    source = f"""
    def handle(arguments):
        param_fields = {collection}
        for field in param_fields:
            if field in arguments:
                return arguments[field]
    """

    assert _names_read(source, OFFSET_CONSTANT) == {"blocked_now_offset"}


@pytest.mark.parametrize(
    "source",
    [
        """
        def handle(arguments, flag):
            if flag:
                key = "since"
            else:
                key = "until"
            return arguments.get(key)
        """,
        """
        def handle(arguments, flag):
            key = "since"
            if flag:
                key = "until"
            return arguments.get(key)
        """,
        """
        def handle(arguments, flag):
            if flag == 1:
                key = "since"
            elif flag == 2:
                key = "until"
            else:
                key = compute()
            return arguments.get(key)
        """,
        """
        def handle(arguments, items):
            key = "since"
            for item in items:
                key = "until"
            return arguments.get(key)
        """,
        """
        def handle(arguments, items):
            key = "since"
            for item in items:
                arguments.get(key)
                key = "until"
        """,
        """
        def handle(arguments, flag):
            key = "since"
            while flag:
                key = "until"
            return arguments.get(key)
        """,
        """
        def handle(arguments):
            try:
                key = "since"
            except ValueError:
                key = "until"
            return arguments.get(key)
        """,
        """
        def handle(arguments):
            try:
                key = "since"
                risky()
                key = "until"
            except ValueError:
                return arguments.get(key)
        """,
        """
        def handle(arguments):
            try:
                risky()
            except ValueError:
                key = "since"
            else:
                key = "until"
            return arguments.get(key)
        """,
    ],
    ids=[
        "if-else",
        "if-without-else",
        "elif-chain-with-an-unknown-arm",
        "after-a-for-loop",
        "carried-into-the-next-pass",
        "after-a-while-loop",
        "try-or-its-handler",
        "handler-reached-from-any-statement",
        "handler-or-else",
    ],
)
def test_a_name_bound_differently_on_each_path_carries_every_key_it_may_hold(source):
    assert _names_read(source) == {"since", "until"}


def test_a_key_read_on_the_right_of_an_assignment_is_the_one_bound_before_it():
    source = """
    def handle(arguments):
        key = "since"
        key = lookup(arguments.get(key))
        return key
    """

    assert _names_read(source) == {"since"}


@pytest.mark.parametrize(
    "call",
    [
        '_text(arguments, "since")',
        '_text(arguments, name="since")',
        '_text(arguments=arguments, name="since")',
        "_text(arguments, OFFSET_SINCE)",
    ],
    ids=["positional", "key-by-keyword", "both-by-keyword", "key-as-constant"],
)
def test_a_key_handed_to_a_helper_is_seen(call):
    source = KEY_READER + f"\ndef handle(arguments):\n    return {call}\n"

    assert _names_read(source, {"OFFSET_SINCE": "since"}) == {"since"}


def test_every_key_a_helper_is_handed_is_seen():
    source = """
    def _window(arguments, start, end):
        return arguments.get(start), arguments.get(end)

    def handle(arguments):
        return _window(arguments, "since", end="until")
    """

    assert _names_read(source) == {"since", "until"}


def test_a_key_handed_to_a_method_or_by_a_keyword_only_parameter_is_seen():
    source = """
    class Tool:
        def _read(self, arguments, *, key):
            return arguments.get(key)

        def handle(self, arguments):
            return self._read(arguments, key="since")
    """

    assert _names_read(source) == {"since"}


@pytest.mark.parametrize(
    "source",
    [
        KEY_READER + '\ndef handle(arguments, other):\n    return _text(other, "since")\n',
        'def bind():\n    key = "since"\n\ndef handle(arguments):\n    return arguments.get(key)',
        'def handle(arguments):\n    key = "since"\n    key = compute()\n    return arguments.get(key)',
        "def handle(arguments):\n    return arguments.get(lowercase_text)",
    ],
    ids=["helper-not-handed-arguments", "binding-in-another-function", "rebound-name", "non-constant-name"],
)
def test_a_name_that_does_not_reach_the_arguments_as_a_key_is_not_counted(source):
    assert _names_read(source, {"lowercase_text": "since"}) == set()


@pytest.mark.parametrize(
    "module,read",
    [
        ("cost_controls_management.py", "blocked_now_offset"),
        ("customer_management.py", "aging_days"),
        ("customer_management.py", "rotting_days"),
    ],
)
def test_a_read_through_a_constant_is_seen_in_the_real_module(module, read):
    assert read in argument_names_read_in(module)
