Solvers
~~~~~~~

.. module:: cellflow.solvers
.. currentmodule:: cellflow
.. autosummary::
    :toctree: genapi

    solvers.OTFlowMatching
    solvers.GENOT
    solvers.Guidance
    solvers.ClassifierFreeGuidance
    solvers.register_solver

.. data:: solvers.SOLVER_REGISTRY
    :type: dict[str, tuple[type, type]]

    Maps a solver name (as passed to ``CellFlow(solver=...)``) to its ``(solver_class, velocity_field_class)``
    pair. Holds ``'otfm'`` and ``'genot'`` by default; extend it with :func:`~cellflow.solvers.register_solver`.
