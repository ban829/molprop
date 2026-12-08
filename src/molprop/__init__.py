"""molprop: molecular property prediction and compound prioritisation.

A reproducible pipeline that goes from raw ChEMBL bioactivity records to a
ranked shortlist of compounds:

    fetch -> standardise -> featurise -> split -> train -> prioritise

Every stage writes its output to disk together with a provenance manifest, so
any number in a report can be traced back to the data and code that produced it.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
