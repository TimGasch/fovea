"""Where on the screen does an instruction place its target?"""
import re
import numpy as np

SIDE = r"(?:far |very |upper |lower |top |bottom |upper-|lower-|top-|bottom-)*"
RIGHT = re.compile(r"\b(?:at|in|on|to|near) (?:the )?"+SIDE+r"right\b(?! of\b| arrow)|\bright (?:end|edge|side|corner|hand)\b|\b(?:top|upper|bottom|lower)[ -]right\b")
LEFT = re.compile(r"\b(?:at|in|on|to|near) (?:the )?"+SIDE+r"left\b(?! of\b| arrow)|\bleft (?:end|edge|side|corner|hand)\b|\b(?:top|upper|bottom|lower)[ -]left\b")
TOP = re.compile(r"\b(?:top|upper)\b|\b(?:title|address|menu|tab|browser tool) ?bar\b|\bheader\b|\bbrowser toolbar\b")
BOTTOM = re.compile(r"\b(?:bottom|lower)\b|\btaskbar\b|\bstatus ?bar\b|\bfooter\b|\bsystem tray\b")


def cues(text):
    """Horizontal and vertical wish: -1, 0 or 1 each."""
    s = " ".join(text.casefold().split())
    return bool(RIGHT.search(s))-bool(LEFT.search(s)), bool(BOTTOM.search(s))-bool(TOP.search(s))


def fits(text, boxes, size):
    """True for every box in the named half of the screen; True everywhere without a cue."""
    dx, dy = cues(text)
    x, y = (boxes[:, 0]+boxes[:, 2])/size[0]-1, (boxes[:, 1]+boxes[:, 3])/size[1]-1
    return (x*dx >= 0) & (y*dy >= 0)


def bonus(text, boxes, size):
    """Zero without a cue, otherwise 0 (wrong end) to 1 (right end) per named axis."""
    dx, dy = cues(text)
    x = (boxes[:, 0]+boxes[:, 2])/2/size[0]
    y = (boxes[:, 1]+boxes[:, 3])/2/size[1]
    return (dx != 0)*(x if dx > 0 else 1-x)+(dy != 0)*(y if dy > 0 else 1-y)
