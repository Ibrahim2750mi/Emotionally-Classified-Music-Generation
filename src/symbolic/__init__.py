"""Symbolic (MIDI) side of the project: EMOPIA preparation, REMI tokenisation and
an independent piano emotion recogniser.

Labels never enter classifier inputs. EMOPIA file names begin with the quadrant
(``Q1_<youtube id>_<n>.mid``), so every loader separates identity/label
metadata from musical content and leakage tests enforce it.
"""
