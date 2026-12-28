# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Programs in small languages, which are a list of tokens instead of text."""

import hashlib

from hypothesis import given, strategies as st


class ProgramError(Exception):
    pass


def read(tokens):
    """Read one nested expression from the end of ``tokens``."""
    if not tokens:
        raise ProgramError("unexpected end")
    token = tokens.pop()
    if token == ")":
        raise ProgramError("unexpected )")
    if token != "(":
        return token
    items = []
    while tokens and tokens[-1] != ")":
        items.append(read(tokens))
    if not tokens:
        raise ProgramError("unclosed (")
    tokens.pop()
    return items


def run(expression, scope, depth=0):
    if depth > 20:
        raise ProgramError("too much recursion")
    if isinstance(expression, int):
        return expression
    if isinstance(expression, str):
        if expression not in scope:
            raise ProgramError("undefined name")
        return scope[expression]
    if not expression:
        return []
    op, *args = expression
    if op == "if":
        if len(args) != 3:
            raise ProgramError("if takes 3 arguments")
        return run(
            args[1] if run(args[0], scope, depth + 1) else args[2], scope, depth + 1
        )
    if op == "let":
        if len(args) != 3 or not isinstance(args[0], str):
            raise ProgramError("let takes a name and 2 arguments")
        value = run(args[1], scope, depth + 1)
        return run(args[2], {**scope, args[0]: value}, depth + 1)
    if op == "fn":
        if len(args) != 2 or not isinstance(args[0], str):
            raise ProgramError("fn takes a name and 1 argument")
        return ("function", args[0], args[1], scope)
    if op == "call":
        if len(args) != 2:
            raise ProgramError("call takes 2 arguments")
        function = run(args[0], scope, depth + 1)
        if not isinstance(function, tuple):
            raise ProgramError("not a function")
        _, name, body, closure = function
        value = run(args[1], scope, depth + 1)
        return run(body, {**closure, name: value}, depth + 1)
    values = [run(arg, scope, depth + 1) for arg in args]
    if op == "list":
        return values
    if op == "+":
        if all(isinstance(v, int) for v in values):
            return sum(values)
        if all(isinstance(v, list) for v in values):
            return [x for v in values for x in v]
        raise ProgramError("cannot add these")
    if op == "head":
        if len(values) != 1 or not isinstance(values[0], list):
            raise ProgramError("head takes a list")
        if not values[0]:
            raise ProgramError("head of empty list")
        return values[0][0]
    if op == "=":
        if len(values) != 2:
            raise ProgramError("= takes 2 arguments")
        return int(values[0] == values[1])
    raise ProgramError("unknown operation")


tokens = st.sampled_from(
    [*"(()))xyz+=", "if", "let", "fn", "call", "list", "head", 0, 1, 2]
)


@given(st.lists(tokens, max_size=40))
def test_expression_language(program):
    try:
        value = run(read(["(", *program][::-1]), {"x": 1})
    except ProgramError:
        return
    assert isinstance(value, (int, list, tuple))


BLOCKS = ["if", "for", "else", "end", "break", "include", "define"]


@given(st.lists(st.sampled_from([*BLOCKS, "text"]) | st.integers(0, 3), max_size=25))
def test_slow_template(template):
    """Check the nesting of a template's blocks, in a test which takes a few ms."""
    hashlib.pbkdf2_hmac("sha256", repr(template).encode(), b"slow", 10_000)
    stack = []
    defined = set()
    included = loops_with_else = 0
    items = iter(template)
    for item in items:
        if item == "define":
            name = next(items, None)
            if not isinstance(name, int) or name in defined:
                return
            if stack:
                return
            stack.append(("define", name))
        elif item == "include":
            name = next(items, None)
            if name not in defined:
                return
            if ("define", name) in stack:
                return
            included += 1
        elif item in ("if", "for"):
            stack.append((item, None))
        elif item == "else":
            if not stack or stack[-1][0] not in ("if", "for"):
                return
            stack[-1] = ("else", stack[-1][0])
        elif item == "break":
            if ("for", None) not in stack:
                return
            if stack[-1] == ("for", None):
                return
        elif item == "end":
            if not stack:
                return
            kind, detail = stack.pop()
            if kind == "define":
                defined.add(detail)
            elif kind == "else" and detail == "for":
                loops_with_else += 1
    if not stack and included >= 2 and len(defined) >= 2:
        assert template.count("define") >= 2
        if loops_with_else:
            assert "else" in template
