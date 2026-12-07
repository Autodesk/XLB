"""
Physics packs: what is specific to one kind of transported quantity.

Each pack builds only on the generic layers (:mod:`xlb.operator` for the steppers and
operators, :mod:`xlb.multiphysics` for modules and couplings), so a new physics is a new
sub-package here rather than changes to the core.
"""
