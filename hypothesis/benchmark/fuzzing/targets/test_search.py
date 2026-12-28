# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Branches which it takes several steps in the right direction to reach."""

from hypothesis import given, strategies as st


@given(st.lists(st.integers(0, 255), max_size=12))
def test_nested_constants(values):
    """Each comparison is easy to pass, but only once we passed the last one."""
    depth = 0
    for value, expected in zip(values, b"hypofuzz", strict=False):
        if value != expected:
            break
        depth += 1
    if depth >= 1:
        reached = "one"
    if depth >= 2:
        reached = "two"
    if depth >= 3:
        reached = "three"
    if depth >= 4:
        reached = "four"
    if depth >= 6:
        reached = "six"
    if depth >= 8:
        reached = "eight"
    assert not depth or reached


MAZE = """
#########
#S.#...B#
##.#.##.#
#..#.#..#
#.##.#.##
#....#.C#
#A##.####
####...D#
#########
""".split()


@given(st.lists(st.sampled_from("NESW"), max_size=60))
def test_maze(moves):
    row = column = 1
    visited = set()
    for move in moves:
        next_row = row + {"N": -1, "S": 1}.get(move, 0)
        next_column = column + {"W": -1, "E": 1}.get(move, 0)
        cell = MAZE[next_row][next_column]
        if cell == "#":
            continue
        row, column = next_row, next_column
        if cell == "A":
            visited.add("A")
        elif cell == "B":
            visited.add("B")
        elif cell == "C":
            visited.add("C")
        elif cell == "D":
            visited.add("D")
    if "A" in visited and "D" in visited:
        assert len(moves) >= 14
    if len(visited) == 4:
        assert len(moves) >= 30


@given(st.integers(), st.integers(), st.text())
def test_related_arguments(a, b, text):
    if a > 1000 and b == a + 1:
        assert a != b
        if len(text) == a % 7:
            assert len(text) < 7
            if text and ord(text[0]) == b % 128:
                assert text.isascii() or len(text) > 1
    if abs(a) > 2**40 and a % 1024 == 0:
        assert a
        if b == -a:
            assert a + b == 0
    if len(text) > 4 and text == text[::-1]:
        assert text[0] == text[-1]
        if len(set(text)) == 3:
            assert len(text) >= 5
