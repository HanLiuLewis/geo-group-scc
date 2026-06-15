"""Geometry-residual group-wise model merging utilities."""

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse
from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left
from geo_group_ssc.geometry.polar import polar_decouple_left
from geo_group_ssc.methods.geo_group_ssc import merge_layer_geo
from geo_group_ssc.methods.polar_group_ssc import merge_layer_polar
from geo_group_ssc.methods.group_ssc import group_merge

__all__ = [
    "cayley",
    "cayley_inverse",
    "orthogonal_procrustes_left",
    "polar_decouple_left",
    "merge_layer_geo",
    "merge_layer_polar",
    "group_merge",
]

