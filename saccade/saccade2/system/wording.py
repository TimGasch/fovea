"""Descriptions of a symbol's look that the concept lists miss ('crossed-out S', 'cloud with an up arrow').

Written from general knowledge of interface symbols and the diagnose half of the blind web test (EXP-130). No v2 text was used."""
import re
from . import more_concepts as mc

A = r"(?:a |an |the |its )?"
UP, DOWN = r"(?:up(?:ward)?s?|upward)", r"(?:down(?:ward)?s?|downward)"
LETTER = r"(?:capital |big |thick |heavy |bold |fat )?(?:letter )?"
RAW = dict(
    close=r"^(?:the |a )?(?:(?:small|little|big|red|white|black|gr[ae]y|round|circled|tiny) ){0,2}(?:x|cross)(?=$| (?:in|on|at|inside|next|right|left|above|below|mark|icon|button|that|of))",
    fill=r"(?:paint|colou?r) (?:can|tin|pot)|tipp(?:ing|ed) (?:bucket|can)|bucket (?:icon|symbol|tool)|pouring (?:bucket|paint)",
    formatpainter=r"paint(?:ing)? roller|roller (?:icon|brush)",
    strike=rf"(?:crossed.out|struck.through|strike.?through) {LETTER}(?:s|t|ab|abc)\b|{LETTER}s (?:with|and) {A}(?:horizontal )?(?:line|stroke)|{LETTER}s crossed out",
    bold=r"(?:thick|heavy|fat|bold|capital) (?:letter )?b\b|\bletter b\b|\bb (?:icon|button)\b",
    italic=r"(?:slanted|leaning|tilted|italic|oblique) (?:capital )?(?:letter )?i\b|\bi (?:that is )?(?:slanted|leaning)",
    underline=rf"(?:underlined|underscored) (?:capital )?(?:letter )?u\b|\bu (?:with|and) {A}line (?:under|below)",
    upload=rf"cloud (?:with|and|containing) {A}(?:{UP}.? ?(?:pointing )?arrow|arrow (?:pointing |going )?{UP})|arrow (?:pointing |going |coming )?{UP} (?:out of|from|over|above) {A}(?:tray|box|bracket|line|bar)|{UP} arrow (?:out of|from|over|above|on|with) {A}(?:tray|box|bracket|line|bar)|(?:tray|bracket|box) with {A}(?:{UP} arrow|arrow (?:pointing )?{UP})",
    download=rf"cloud (?:with|and|containing) {A}(?:{DOWN}.? ?(?:pointing )?arrow|arrow (?:pointing |going )?{DOWN})|arrow (?:pointing |going )?{DOWN} (?:into|onto|to|over|above|in) {A}(?:tray|box|bracket|line|bar)|{DOWN} arrow (?:into|onto|over|above|on|in|with) {A}(?:tray|box|bracket|line|bar)|(?:tray|bracket|box) with {A}(?:{DOWN} arrow|arrow (?:pointing )?{DOWN})",
    library=r"books? (?:standing |lined up )?(?:on|in) (?:a |the )?(?:shelf|row)|book ?(?:shelf|case)|standing books",
    theme=r"half.?(?:filled|black|dark|shaded|and.half) circle|circle (?:that is )?half (?:filled|black|dark|shaded)|contrast (?:icon|circle)|sun and moon",
    github=r"(?:cat|octopus|octocat) (?:logo|silhouette|icon)",
    menu=r"(?:three|3|stacked|parallel) (?:stacked |parallel |short |horizontal )*(?:lines|bars|stripes)|burger (?:menu|icon|button)",
    dots=r"(?:three|3) (?:little |small |tiny |vertical |horizontal |stacked )*(?:dots|points|circles)\b|dots (?:in a row|menu|icon)",
    copy=r"(?:two|2|stacked|overlapping) (?:overlapping |stacked )?(?:pages|sheets|papers|squares|rectangles|documents|files)\b",
    fullscreen=r"(?:four|4) (?:outward |diagonal |corner )?(?:arrows|corners|brackets)(?! (?:move|cross))|corner brackets",
    expandicon=r"(?:two )?(?:diagonal|outward) (?:outward )?arrows|arrows pointing (?:outwards?|away|apart|to the corners)",
    collapseicon=r"arrows pointing (?:inwards?|together|to each other|towards each other)|inward arrows",
    external=rf"(?:box|square) with {A}arrow|arrow (?:pointing |coming |going )?(?:out of|leaving) {A}(?:box|square|frame)",
    sidebar=r"(?:side ?bar|side panel|panel) (?:icon|button|symbol|toggle)|(?:window|rectangle|square) (?:divided|split|with (?:a |its )?(?:left|right) (?:side|part|column|bar|panel))",
    extensions=r"(?:four|4|three|3) (?:small )?(?:squares|blocks)(?! (?:grid|in a grid))|building blocks|blocks icon",
    grid=r"(?:nine|9) (?:small )?(?:dots|squares)|grid of (?:dots|squares|tiles)|squares in a grid",
    mail=r"\benvelope\b|(?:closed|open) letter icon|letter envelope",
    trash=r"(?:rubbish|dust|waste|garbage|trash|recycle)[ -]?(?:bin|basket|can)|\bbin\b (?:icon|button|symbol)",
    settings=r"\bgears?\b|cog ?wheel|\bcog\b|toothed wheel",
    search=r"magnif\w+|looking glass|\bloupe\b",
    comment=r"(?:speech|chat|talk|message|thought) (?:bubbles?|balloons?)|talking bubble",
    branch=r"(?:git )?(?:branch|fork|merge|pull request)\w* (?:icon|symbol|button)|branching lines",
    clock=r"clock (?:with|and) .*arrow|(?:round )?clock (?:face|icon)|clock\b",
    send=r"paper (?:air)?plane",
    location=r"(?:map|location) (?:pin|marker)|(?:pin|marker) on (?:a )?map|teardrop pin",
    compass=r"navigation arrow|compass",
    table=r"table grid|grid (?:of cells|table)|spreadsheet icon",
    alignleft=r"(?:left.aligned|lines (?:aligned|flush) (?:to the )?left)(?: text| lines)?",
    aligncenter=r"cent(?:er|re)(?:ed|d)?(?:.aligned)? (?:text|lines)|lines cent(?:er|re)d",
    alignright=r"(?:right.aligned|lines (?:aligned|flush) (?:to the )?right)(?: text| lines)?",
    textbox=r"(?:letter|capital) t (?:icon|button|tool)|\bt (?:icon|button|tool)\b",
    user=r"(?:person|user|human|head|people) (?:silhouette|outline|figure|head|icon|symbol|button)|head and shoulders",
    hideeye=r"eye (?:with|and) .*(?:line|slash|cross\w*)|(?:crossed|struck).out eye",
    eye=r"(?<!bull's )\beye\b",
    pin=r"push ?pin|thumb ?tack|drawing pin",
    picture=r"(?:picture|image|photo|mountains?) (?:icon|symbol|button|with (?:a )?(?:sun|mountains?))|landscape (?:icon|picture)",
    skipnext=r"double (?:right )?arrows? (?:pointing )?(?:to the )?right|double right (?:arrow|triangle)|fast.?forward",
    skipprev=r"double (?:left )?arrows? (?:pointing )?(?:to the )?left|double left (?:arrow|triangle)|rewind",
    stopicon=r"(?:square )?stop (?:button|icon|square)|filled square (?:icon|button)",
    code=r"(?:angle|pointed|chevron) brackets|(?:curly )?braces? (?:icon|symbol)|</?>",
)
assert set(RAW) <= set(mc.ALL), set(RAW)-set(mc.ALL)
RULES = [(mc.ALL.index(k), re.compile(rf"(?<![\w-])(?:{v})")) for k, v in RAW.items()]
# "The trophy", "the headphones": a bare picture word that no text on the screen contains.
BARE = re.compile(r"^(?:the |a |an )?((?:[\w'-]+ ){0,2}[\w'-]+?)(?:,? (?:in|on|at|near|with) .*)?$")
QUOTED = re.compile(r"""(?:^|\s)['"‘“„].+?['"’”]""")


def phrase(text):
    """Concept index of a described look, or None. The earliest, then longest phrase wins."""
    s = " ".join(text.casefold().split())
    if QUOTED.search(s):
        return None
    hits = [(m.start(), -len(m[0]), k) for k, p in RULES if (m := p.search(s))]
    return min(hits)[2] if hits else None


def read(text):
    """A specific new concept of the word lists beats a look (EXP-138), a look beats the general old concepts."""
    known = mc.read(text)
    if known is not None and known >= mc.OLD:
        return known
    k = phrase(text)
    return known if k is None else k


def bare(text, k, ocr):
    """True if the text is little more than the name of concept k and no recognised text shows that name."""
    from .bare_names import visible
    m = BARE.match(" ".join(text.casefold().split()))
    if not m or k is None or k < mc.OLD:
        return False
    w = mc.WORDS[k-mc.OLD].search(m[1])
    return bool(w) and len(w[0]) >= .6*len(m[1]) and not visible(w[0], ocr)
