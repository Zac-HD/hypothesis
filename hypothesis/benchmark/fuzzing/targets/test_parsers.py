# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Parsers, where most random inputs are rejected before they get very far."""

import string
import struct
import zlib

from hypothesis import given, strategies as st


class ParseError(Exception):
    pass


def parse_or_none(parse, value):
    try:
        return parse(value)
    except ParseError:
        return None


class Arithmetic:
    """Recursive descent over ``+ - * / ( ) min max`` and integers."""

    def __init__(self, text):
        self.text = text
        self.i = 0

    def peek(self):
        while self.text[self.i : self.i + 1] == " ":
            self.i += 1
        return self.text[self.i : self.i + 1]

    def expect(self, char):
        if self.peek() != char:
            raise ParseError(f"expected {char!r} at {self.i}")
        self.i += 1

    def sum(self):
        value = self.product()
        while (op := self.peek()) and op in "+-":
            self.i += 1
            right = self.product()
            value = value + right if op == "+" else value - right
        return value

    def product(self):
        value = self.atom()
        while (op := self.peek()) and op in "*/":
            self.i += 1
            right = self.atom()
            if op == "*":
                value *= right
            elif right == 0:
                raise ParseError("division by zero")
            else:
                value //= right
        return value

    def atom(self):
        char = self.peek()
        if char == "-":
            self.i += 1
            return -self.atom()
        if char == "(":
            self.i += 1
            value = self.sum()
            self.expect(")")
            return value
        start = self.i
        if char.isdigit():
            while self.text[self.i : self.i + 1].isdigit():
                self.i += 1
            return int(self.text[start : self.i])
        while self.text[self.i : self.i + 1].isalpha():
            self.i += 1
        name = self.text[start : self.i]
        if name not in ("min", "max"):
            raise ParseError(f"unexpected {name or char!r}")
        self.expect("(")
        args = [self.sum()]
        while self.peek() == ",":
            self.i += 1
            args.append(self.sum())
        self.expect(")")
        return min(args) if name == "min" else max(args)


def evaluate(text):
    parser = Arithmetic(text)
    value = parser.sum()
    if parser.peek():
        raise ParseError("trailing text")
    return value


@given(st.text("0123456789+-*/(), minax", max_size=30))
def test_arithmetic(text):
    value = parse_or_none(evaluate, text)
    if value is not None:
        assert evaluate(f"-({text})") == -value


def parse_config(text):
    """Parse an ini-like format with typed values and references."""
    result = {}
    section = None
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            if not line.endswith("]"):
                raise ParseError("unclosed section")
            section = line[1:-1]
            if not section:
                raise ParseError("unnamed section")
            if section in result:
                raise ParseError("duplicate section")
            result[section] = {}
            continue
        key, equals, value = line.partition("=")
        if section is None:
            raise ParseError("no section")
        if not equals or not key:
            raise ParseError("not an assignment")
        if value in ("yes", "no"):
            parsed = value == "yes"
        elif value.startswith("$"):
            if value[1:] not in result[section]:
                raise ParseError("unknown reference")
            parsed = result[section][value[1:]]
        elif value.startswith("0x"):
            if not value[2:] or set(value[2:]) - set("0123456789abcdef"):
                raise ParseError("bad hexadecimal number")
            parsed = int(value[2:], 16)
        elif value and not set(value) - set("0123456789"):
            parsed = int(value)
        else:
            parsed = value
        if key in result[section] and result[section][key] != parsed:
            raise ParseError("conflicting values")
        result[section][key] = parsed
    return result


@given(st.lists(st.text("ab01x$=[]#", max_size=8) | st.sampled_from(["[a]", "a=yes"])))
def test_config(lines):
    parsed = parse_or_none(parse_config, "\n".join(lines))
    if parsed is not None:
        assert parse_config("\n".join(["# comment", *lines])) == parsed


def decode_records(data):
    """Decode a header, then records with a type, length, value and checksum."""
    if data[:1] != b"R":
        raise ParseError("bad magic number")
    if len(data) < 3:
        raise ParseError("truncated header")
    version, count = data[1], data[2]
    if version not in (1, 2):
        raise ParseError("unsupported version")
    records = []
    i = 3
    for _ in range(count):
        if len(data) < i + 2:
            raise ParseError("truncated record")
        kind, length = data[i], data[i + 1]
        value = data[i + 2 : i + 2 + length]
        i += 2 + length
        if len(value) != length:
            raise ParseError("truncated value")
        if version == 2:
            if len(data) < i + 1:
                raise ParseError("truncated checksum")
            if data[i] != zlib.crc32(value) & 0xFF:
                raise ParseError("bad checksum")
            i += 1
        if kind == 0:
            records.append(value)
        elif kind == 1:
            if length not in (1, 2, 4):
                raise ParseError("bad integer size")
            records.append(int.from_bytes(value, "big"))
        elif kind == 2:
            if length != 8:
                raise ParseError("bad float size")
            records.append(struct.unpack(">d", value)[0])
        elif kind == 3:
            records.append(decode_records(value))
        else:
            raise ParseError("unknown record")
    return records


@given(st.binary(max_size=40))
def test_binary_records(data):
    records = parse_or_none(decode_records, data)
    if records is not None:
        assert len(records) == data[2]


@given(st.text(string.printable, max_size=40))
def test_quoted_fields(text):
    """Split a line on commas, with quotes and backslash escapes."""
    fields = [""]
    state = "start"
    for char in text:
        if state == "escape":
            fields[-1] += {"n": "\n", "t": "\t"}.get(char, char)
            state = "quoted"
        elif state == "quoted":
            if char == "\\":
                state = "escape"
            elif char == '"':
                state = "closed"
            else:
                fields[-1] += char
        elif char == ",":
            fields.append("")
            state = "start"
        elif state == "closed":
            if char == '"':
                fields[-1] += char
                state = "quoted"
            elif not char.isspace():
                return
        elif state == "start" and char == '"':
            state = "quoted"
        elif char == '"':
            return
        else:
            fields[-1] += char
            state = "plain"
    if state in ("start", "plain", "closed"):
        assert len(fields) <= text.count(",") + 1


def digits(text, i, n):
    part = text[i : i + n]
    if len(part) != n or set(part) - set("0123456789"):
        raise ParseError(f"expected {n} digits at {i}")
    return int(part), i + n


def parse_timestamp(text):
    """Parse some of ISO 8601, as (year, day, seconds, offset in minutes)."""
    year, i = digits(text, 0, 4)
    if text[i : i + 1] != "-":
        raise ParseError("expected a hyphen")
    i += 1
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if text[i : i + 1] == "W":
        week, i = digits(text, i + 1, 2)
        if not 1 <= week <= 53 or text[i : i + 1] != "-":
            raise ParseError("bad week")
        weekday, i = digits(text, i + 1, 1)
        if not 1 <= weekday <= 7:
            raise ParseError("bad day of the week")
        day = (week - 1) * 7 + weekday
    else:
        month, i = digits(text, i, 2)
        if not 1 <= month <= 12:
            raise ParseError("bad month")
        lengths = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        if text[i : i + 1] != "-":
            raise ParseError("expected a hyphen")
        day, i = digits(text, i + 1, 2)
        if day == 29 and month == 2 and not leap:
            raise ParseError("not a leap year")
        if not 1 <= day <= lengths[month - 1]:
            raise ParseError("bad day of the month")
        day += sum(lengths[: month - 1])
    if i == len(text):
        return year, day, 0, None
    if text[i] != "T":
        raise ParseError("expected a time")
    hour, i = digits(text, i + 1, 2)
    minute = second = 0
    if text[i : i + 1] == ":":
        minute, i = digits(text, i + 1, 2)
        if text[i : i + 1] == ":":
            second, i = digits(text, i + 1, 2)
    if hour == 24:
        if minute or second:
            raise ParseError("after midnight")
    elif hour > 24 or minute > 59:
        raise ParseError("bad time")
    if second > 59 and (second > 60 or minute != 59):
        raise ParseError("bad second")
    offset = None
    if text[i : i + 1] == "Z":
        offset = 0
        i += 1
    elif text[i : i + 1] in ("+", "-"):
        sign = -1 if text[i] == "-" else 1
        offset, i = digits(text, i + 1, 2)
        offset *= 60
        if text[i : i + 1] == ":":
            extra, i = digits(text, i + 1, 2)
            offset += extra
        if sign == -1 and offset == 0:
            raise ParseError("negative zero offset")
        offset *= sign
    if i != len(text):
        raise ParseError("trailing text")
    return year, day, hour * 3600 + minute * 60 + second, offset


@given(st.text("01234569-:TWZ+", max_size=25))
def test_timestamp(text):
    parsed = parse_or_none(parse_timestamp, text)
    if parsed is not None:
        assert 1 <= parsed[1] <= 371
        assert 0 <= parsed[2] <= 24 * 3600


class Pattern:
    """Parse the syntax of regular expressions, to the longest text they match."""

    def __init__(self, text):
        self.text = text
        self.i = 0
        self.groups = []

    def next(self):
        if self.i == len(self.text):
            raise ParseError("unexpected end")
        self.i += 1
        return self.text[self.i - 1]

    def accept(self, prefix):
        if self.text.startswith(prefix, self.i):
            self.i += len(prefix)
            return True
        return False

    def alternatives(self):
        longest = self.sequence()
        while self.accept("|"):
            longest = max(longest, self.sequence())
        return longest

    def sequence(self):
        total = 0
        while self.i < len(self.text) and self.text[self.i] not in "|)":
            length = self.atom()
            if self.accept("*"):
                length = float("inf") if length else 0
            elif self.accept("{"):
                least = self.number()
                most = self.number() if self.accept(",") else least
                if not self.accept("}"):
                    raise ParseError("unclosed repeat")
                if most < least:
                    raise ParseError("repeat is backwards")
                length = most * length if length else 0
            total += length
        return total

    def number(self):
        value = self.next()
        if value not in "0123":
            raise ParseError("expected a number")
        return int(value)

    def atom(self):
        char = self.next()
        if char == "[":
            self.character_class()
        elif char == "(":
            return self.group()
        elif char == "\\":
            escaped = self.next()
            if escaped in "0123":
                if int(escaped) >= len(self.groups):
                    raise ParseError("unknown group")
                if self.groups[int(escaped)] is None:
                    raise ParseError("reference to an open group")
                return self.groups[int(escaped)]
            if escaped == "b":
                return 0
        elif char in "*{":
            raise ParseError("nothing to repeat")
        return 1

    def group(self):
        if self.accept("?"):
            if self.accept(":"):
                length = self.alternatives()
            elif self.accept("=") or self.accept("!"):
                self.alternatives()
                length = 0
            else:
                raise ParseError("unknown extension")
        else:
            index = len(self.groups)
            self.groups.append(None)
            length = self.groups[index] = self.alternatives()
        if not self.accept(")"):
            raise ParseError("unclosed group")
        return length

    def character_class(self):
        self.accept("^")
        chars = [self.next()]
        while not self.accept("]"):
            char = self.next()
            if char == "-" and not self.text.startswith("]", self.i):
                end = self.next()
                if end < chars[-1]:
                    raise ParseError("range is backwards")
                char = end
            chars.append(char)


def longest_match(text):
    parser = Pattern(text)
    longest = parser.alternatives()
    if parser.i < len(text):
        raise ParseError("unopened group")
    return longest


@given(st.text("ab0123*{},()|[]^-?:=!\\", max_size=25))
def test_pattern_syntax(text):
    longest = parse_or_none(longest_match, text)
    if longest is not None:
        assert longest_match(f"(?:{text})") == longest
