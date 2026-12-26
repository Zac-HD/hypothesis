# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType
from typing import TypedDict

import pytest

from hypothesis import given, strategies as st
from hypothesis.errors import InvalidArgument

from tests.common.debug import assert_all_examples, check_can_generate_examples

alias = int | str


class A(TypedDict):
    a: int


class B(TypedDict):
    a: A
    b: alias


@given(st.from_type(B))
def test_complex_forward_ref_in_typed_dict(d):
    assert isinstance(d["a"], dict)
    assert isinstance(d["a"]["a"], int)
    assert isinstance(d["b"], (int, str))


def test_complex_forward_ref_in_typed_dict_local():
    local_alias = int | str

    class C(TypedDict):
        a: A
        b: local_alias

    c_strategy = st.from_type(C)
    with pytest.raises(InvalidArgument):
        check_can_generate_examples(c_strategy)


def test_error_names_the_unresolvable_keys_of_typed_dict():
    class D(TypedDict):
        a: int
        b: NotDefined  # noqa: F821

    with pytest.raises(InvalidArgument, match=r"Could not resolve .* for 'b'"):
        check_can_generate_examples(st.from_type(D))


class HasOptionalUnresolvable:
    def __init__(self, a: int, b: NotDefined | None = None):  # noqa: F821
        self.a = a
        self.b = b


@pytest.mark.parametrize("strategy", [st.builds, st.from_type])
def test_can_ignore_unresolvable_annotation_of_optional_argument(strategy):
    assert_all_examples(
        strategy(HasOptionalUnresolvable),
        lambda x: isinstance(x.a, int) and x.b is None,
    )


def test_inherited_dataclass_fields_resolve_in_the_defining_module(monkeypatch):
    # `alias` is a different type in each module
    parent = ModuleType("parent_module")
    monkeypatch.setitem(sys.modules, "parent_module", parent)
    parent.alias = bytes
    exec(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\nclass Parent:\n    inherited: alias",
        vars(parent),
    )

    @dataclass
    class Child(parent.Parent):
        own: alias

    assert_all_examples(
        st.from_type(Child),
        lambda c: isinstance(c.inherited, bytes) and isinstance(c.own, int | str),
    )
