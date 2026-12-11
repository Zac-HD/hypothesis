# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Branch coverage is collected by Hypothesis itself; see hypothesis.internal.branches."""

from hypothesis.internal.branches import (
    _BRANCH_CACHE,
    _BRANCHES_BY_OFFSET,
    Branch,
    BranchTracer as CoverageCollector,
    Location,
    should_trace,
    stdlib_path,
)

__all__ = [
    "_BRANCHES_BY_OFFSET",
    "_BRANCH_CACHE",
    "Branch",
    "CoverageCollector",
    "Location",
    "should_trace",
    "stdlib_path",
]
