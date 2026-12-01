"""Saccade: tiny GUI grounding models that give small local LLMs the ability to click.

    from saccade import Saccade
    model = Saccade.from_pretrained("saccade-1-6m")
    hit = model.locate("screenshot.png", "the 'Save' button")
"""

from .pipeline import Hit, Saccade

__all__ = ["Saccade", "Hit"]
__version__ = "0.1.0"
