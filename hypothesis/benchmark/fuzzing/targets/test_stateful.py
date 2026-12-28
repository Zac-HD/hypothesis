# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Stateful tests, which reach some branches only after a sequence of steps."""

from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule


class Connection:
    """One end of a connection, which sends numbered messages in transactions."""

    def __init__(self):
        self.state = "closed"
        self.attempts = 0
        self.expected = 0
        self.pending = []
        self.saved = []
        self.savepoints = []

    def handle(self, message, n):
        if message == "reset":
            if self.state == "locked" and n != 3:
                return "locked"
            self.__init__()
            return "ok"
        if self.state == "locked":
            return "locked"
        if message == "hello":
            if self.state != "closed":
                return "already open"
            self.state = "greeted"
            return "ok"
        if message == "login":
            if self.state != "greeted":
                return "unexpected login"
            if n != 2:
                self.attempts += 1
                if self.attempts == 3:
                    self.state = "locked"
                    return "locked"
                return "wrong password"
            self.state = "ready"
            return "ok"
        if self.state not in ("ready", "transaction"):
            return "not logged in"
        if message == "begin":
            if self.state == "transaction":
                self.savepoints.append(len(self.pending))
                return "nested"
            self.state = "transaction"
            return "ok"
        if self.state != "transaction":
            return "not in a transaction"
        if message == "write":
            if n < self.expected:
                return "duplicate"
            if n > self.expected:
                self.pending.clear()
                self.savepoints.clear()
                self.state = "ready"
                return "lost a message"
            self.pending.append(n)
            self.expected = (self.expected + 1) % 4
            return "ok"
        if message == "rollback":
            if self.savepoints:
                del self.pending[self.savepoints.pop() :]
                return "partial"
            self.pending.clear()
        else:
            if self.savepoints:
                self.savepoints.pop()
                return "partial"
            if not self.pending:
                return "empty"
            if len(self.pending) > 4:
                self.pending.clear()
                self.state = "ready"
                return "too large"
            self.saved += self.pending
            self.pending.clear()
        self.state = "ready"
        return "ok"


class ConnectionMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.connection = Connection()

    @rule(
        message=st.sampled_from(
            ["hello", "login", "begin", "write", "commit", "rollback", "reset"]
        ),
        n=st.integers(0, 3),
    )
    def send(self, message, n):
        self.connection.handle(message, n)

    @invariant()
    def only_has_pending_messages_in_a_transaction(self):
        if self.connection.state != "transaction":
            assert not self.connection.pending
            assert not self.connection.savepoints


TestConnection = ConnectionMachine.TestCase


class FileSystem:
    """A tree of directories, with files, links and renames."""

    def __init__(self):
        self.root = {}

    def resolve(self, path, *, follow=8):
        """The directory which contains ``path``, and its name there."""
        directory = self.root
        for i, name in enumerate(path[:-1]):
            entry = directory.get(name)
            if isinstance(entry, tuple):
                if not follow:
                    return "loop"
                return self.resolve([*entry, *path[i + 1 :]], follow=follow - 1)
            if entry is None:
                return "missing"
            if not isinstance(entry, dict):
                return "not a directory"
            directory = entry
        return directory, path[-1]

    def create(self, path, entry):
        found = self.resolve(path)
        if isinstance(found, str):
            return found
        directory, name = found
        if name in directory:
            return "exists"
        directory[name] = entry
        return "ok"

    def remove(self, path):
        found = self.resolve(path)
        if isinstance(found, str):
            return found
        directory, name = found
        if name not in directory:
            return "missing"
        if directory[name] == {}:
            del directory[name]
            return "removed directory"
        if isinstance(directory[name], dict):
            return "not empty"
        del directory[name]
        return "ok"

    def rename(self, old, new):
        source = self.resolve(old)
        target = self.resolve(new)
        if isinstance(source, str) or isinstance(target, str):
            return "bad path"
        entry = source[0].get(source[1])
        if entry is None:
            return "missing"
        existing = target[0].get(target[1])
        if existing is entry:
            return "same"
        if isinstance(entry, dict):
            if contains(entry, target[0]):
                return "inside itself"
            if existing is not None and existing != {}:
                return "would overwrite"
        elif isinstance(existing, dict):
            return "is a directory"
        del source[0][source[1]]
        target[0][target[1]] = entry
        return "ok"


def contains(tree, directory):
    return tree is directory or any(
        contains(entry, directory) for entry in tree.values() if isinstance(entry, dict)
    )


paths = st.lists(st.sampled_from("abc"), min_size=1, max_size=4)


class FileSystemMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.fs = FileSystem()

    @rule(path=paths)
    def make_directory(self, path):
        self.fs.create(path, {})

    @rule(path=paths, contents=st.integers(1, 2))
    def make_file(self, path, contents):
        self.fs.create(path, contents)

    @rule(path=paths, to=paths)
    def make_link(self, path, to):
        self.fs.create(path, tuple(to))

    @rule(path=paths)
    def remove(self, path):
        self.fs.remove(path)

    @rule(old=paths, new=paths)
    def rename(self, old, new):
        self.fs.rename(old, new)

    @invariant()
    def is_a_tree(self):
        seen = set()

        def visit(directory):
            assert id(directory) not in seen
            seen.add(id(directory))
            for entry in directory.values():
                if isinstance(entry, dict):
                    visit(entry)

        visit(self.fs.root)


TestFileSystem = FileSystemMachine.TestCase
