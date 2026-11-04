"""Shared registered design/bindings for the combined Goal30 native pilot.

Preparation is performed once by build_v30_native_image_jobs; this module does
not create a second stage or duplicate an account's job.
"""
from tools.build_v30_native_image_jobs import ROOT,DESIGN,read,sha,bind
