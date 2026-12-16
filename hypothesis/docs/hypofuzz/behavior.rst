Custom coverage events
======================

HypoFuzz collects branch coverage of your code on every input. However, we know that there are many things code can do that aren't captured by
the set of executed branches.

We therefore treat the :func:`hypothesis.event` function as a "virtual" branch. While not
part of the control-flow graph, we treat inputs which produce a new event the same
as inputs which execute a new branch.

You can take advantage of this by using :func:`hypothesis.event` to guide HypoFuzz towards
interesting parts of your code. This might include categories of behavior, boundary conditions, etc; particularly those which are not already represented by a branch in your code. HypoFuzz will direct its fuzzing efforts towards these areas. (And as a bonus, you'll get :ref:`summary statistics <statistics>` about the events when running Hypothesis!)

For example, if you are testing a url parser, you might consider strings with multiple domains to be a particularly interesting case. You can give HypoFuzz a virtual branch in this case with :func:`hypothesis.event`:

.. code-block:: python

    from hypothesis import event, given, strategies as st

    @given(st.urls())
    def test_parse_url(url: str):
        if len(url.split(".")) > 2:
            event("multiple_domains")

        parse_url(url)

(Though if ``parse_url`` already has a branch for the multiple-domain case, then adding a virtual branch like this is unlikely to help.)

Finally, `this blog post
<https://blog.foretellix.com/2016/12/23/verification-coverage-and-maximization-the-big-picture/>`__
gives a good overview of this coverage-driven verification workflow.

.. _hypofuzz-nopython:

Testing code which isn't Python
-------------------------------

Sometimes the code under test isn't running in the Python process at all: for example, a web service tested over HTTP by `Schemathesis <https://schemathesis.readthedocs.io/en/stable/>`__, or a database tested through its client. The branch coverage of the Python test code then says little about what the code under test did, and each new branch in your HTTP client would count as a discovery worth exploring further.

``hypothesis fuzz --nopython`` ignores the coverage of Python code entirely, so that :func:`hypothesis.event` and :func:`hypothesis.target` are the only things which guide the fuzzer. Report whatever you can observe about what the code under test did:

.. code-block:: python

    import requests

    from hypothesis import event, given, strategies as st, target

    @given(st.text())
    def test_search(query: str):
        response = requests.get("http://localhost:8000/search", params={"q": query})
        event(f"status: {response.status_code}")
        target(len(response.json().get("results", [])), label="number of results")
        assert response.status_code < 500

A test which reports no events or targets gets no feedback at all under ``--nopython``, and HypoFuzz can do no better than random generation for it.
