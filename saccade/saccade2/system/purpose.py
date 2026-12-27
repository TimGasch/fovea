"""Sentences that describe a purpose ('make the text heavier') instead of the look of a symbol.

Written once for all concepts from general knowledge of user interfaces, as alternatives to icon_concepts.WORDS."""
import re
from .icon_concepts import KEYS

VERB = re.compile(r"^(?:please )?(?:open|show|see|view|go|get|make|set|change|switch|toggle|turn|start|stop|begin|end|add|insert|create|remove|delete|clear|reset|send|write|check|look|find|"
                  r"move|jump|return|leave|exit|quit|hide|expand|collapse|enlarge|shrink|increase|decrease|adjust|choose|pick|select|mark|save|store|keep|take|record|speak|listen|hear|play|"
                  r"continue|resume|load|fetch|put|place|throw|discard|cancel|reverse|repeat|erase|draw|colou?r|fill|align|format|print|share|give|rate|report|log|sign|read|access|browse|"
                  r"launch|display|bring|enter|fit|zoom|mute|silence|raise|lower|update|sync|protect|secure|call|contact|message|reply|post|attach|connect|visit|translate|navigate|narrow|arrange|order|reorder|rename|modify|undo|redo)\b", re.I)
P = dict(
    search=r"look (?:something |for )|find (?:something|a|an|text|items|products|articles) |start searching",
    close=r"clear (?:the |this |my )?(?:\w+ )?(?:input|query|filter|field|text)\b|(?:exit|quit|leave) (?:the |this )?(?:app|application|program|window|dialog|full)|(?:hide|remove|get rid of) (?:the |this )?(?:banner|popup|pop-up|notice|message|dialog|ad)\b|cancel (?:the |this )?(?:dialog|search)",
    minimize=r"(?:hide|send|shrink|collapse) (?:the |this )?window(?: to| in)?|to the taskbar$",
    maximize=r"(?:enlarge|expand) (?:the |this )?window|window (?:fill|bigger|larger|full size)",
    plus=r"(?:enlarge|magnify) (?:the |this )?(?:map|page|view|image|canvas)|increase (?:the )?(?:quantity|amount|number|zoom)|(?:map|page|view|image) (?:larger|bigger)|start (?:a )?new (?:chat|document|file|note|conversation)|create (?:a |an )?new",
    minus=r"decrease|reduce (?:the )?(?:quantity|amount|number|zoom)|(?:map|page|view|image) smaller",
    back=r"(?:go|return|get|navigate|jump) (?:back )?to the (?:previous|last) (?:page|screen|site|folder|view)|(?:one|a) (?:page|step) back",
    forward=r"(?:one|a) (?:page|step) forward|(?:go|move) (?:to the )?next page in (?:the )?history",
    refresh=r"(?:load|fetch|update) (?:the |this )?(?:page|site|website|view|list|content)(?: again)?|start (?:the )?(?:page|loading) again|sync(?:hroni[sz]e)?\b",
    next=r"(?:move|advance|skip|jump|switch) to the (?:next|following)|see the (?:next|following)",
    previous=r"(?:move|skip|jump|switch) (?:back )?to the (?:previous|preceding)|see the (?:previous|preceding)",
    scrollup=r"(?:go|jump|return|move|get) (?:back )?(?:up )?to the (?:top|beginning) of",
    scrolldown=r"(?:go|jump|move|scroll) (?:further )?down",
    menu=r"(?:open|show|expand|display) (?:the )?(?:side |left |page )?(?:menu|navigation)$",
    dots=r"(?:see|show|open|display|find|get) (?:the )?(?:more|further|additional|other|extra) (?:\w+ )?(?:options|actions|commands|choices|functions|settings)|overflow menu",
    settings=r"(?:change|adjust|open|configure|edit|modify) (?:the |my |app |application |system )*(?:settings|preferences|configuration|options)|configure\b",
    home=r"(?:go|return|get|navigate|jump) (?:back )?(?:to )?(?:the )?(?:home|main|start|front) ?(?:page|screen)|go home",
    star=r"(?:mark|save|add|store|remember|keep) .*(?:for later|as (?:a )?favou?rite|to (?:my |the )?(?:favou?rites|bookmarks))|(?:give|rate) .*star",
    bell=r"(?:check|see|view|read|show|open) (?:the |my |new |recent |latest )*(?:notifications?|alerts)|remind(?:er|ed)? ",
    user=r"(?:log|sign) (?:me )?in|(?:open|view|see|manage|access|go to|show|edit) (?:the |my |your )*(?:user )?(?:profile|account)",
    cart=r"(?:items|products|things) (?:i|you) (?:want to|will|are going to) buy|check ?out\b",
    mail=r"(?:send|write|compose) (?:an? |the )?(?:new )?(?:e-?mail|message)|by e-?mail",
    phone=r"(?:make|start) (?:a |an )?(?:phone |voice )?call|call (?:the |this |us|them|someone)",
    trash=r"(?:delete|discard|throw away|get rid of) (?:the |this |my |all )?(?:\w+ )?(?:file|item|message|mail|e-?mail|entry|note|photo|picture|folder|selection|record|draft)|remove (?:the |this )?(?:item|file|entry)",
    save=r"(?:save|store|keep) (?:the |this |my |your )?(?:\w+ )?(?:work|progress|document|file|changes|drawing|note|picture|screenshot)",
    undo=r"(?:take back|reverse|cancel|undo) (?:the |my )?(?:last|previous|latest) (?:\w+ )?(?:step|action|change|edit)|one step back in",
    redo=r"(?:restore|repeat|reapply) (?:the )?(?:last |undone |previous )(?:\w+ )?(?:step|action|change|edit)",
    copy=r"(?:make|create) a (?:copy|duplicate)|duplicate (?:the|this)|put .* (?:on|in|into|to) the clipboard",
    cut=r"(?:move|cut) (?:the )?(?:selection|selected \w+) (?:to|into) the clipboard",
    paste=r"insert (?:the )?(?:\w+ )?(?:from the clipboard|copied)|(?:put|place) (?:the )?copied",
    print=r"(?:put|get|have) .* on paper|paper copy|send .* to (?:the |a )?printer",
    share=r"(?:send|give|pass) (?:the |this |a )?(?:page|link|file|article|video|post|document|photo) (?:to|with)|share (?:with|a|my|it)",
    download=r"(?:save|store|get|fetch) .*(?:to|on) (?:my |the |this |your )?(?:computer|pc|device|disk|drive)|get (?:the |a )?(?:file|installer)",
    upload=r"(?:send|add|attach|transfer) (?:a |an |the |my )?(?:local )?(?:file|files|photo|document)s?(?: from (?:my |the |this )?(?:computer|pc|device))?$",
    edit=r"(?:edit|modify|rename|change|rewrite) (?:the |this |my |a )?(?:name|title|text|entry|page|file|folder|message|profile|post|comment|description|article|section)|draw (?:freehand|by hand|with)|write by hand",
    eraser=r"(?:erase|rub out|wipe) ",
    fill=r"(?:fill|colou?r) (?:a |an |the )?(?:closed |whole |enclosed |selected )?(?:area|shape|region|background)",
    picker=r"(?:take|copy|sample|grab|read) (?:a |the )?colou?r from|sample a colou?r",
    fontcolor=r"(?:change|set|choose|pick) the colou?r of the (?:text|font|letters|writing)|colou?r the (?:text|letters)",
    highlight=r"(?:mark|highlight) (?:the )?(?:selected )?text",
    bold=r"(?:make|set) .*(?:text|font|letters|words?).* (?:thick|heav|strong|bold)\w*",
    italic=r"(?:make|set) .*(?:text|font|letters|words?).* (?:slant|oblique|italic)\w*|slant ",
    underline=r"(?:put|draw|add) a line (?:under|below) ",
    alignleft=r"(?:move|set|push) the (?:text|paragraph) to the left",
    aligncenter=r"(?:move|set|put) the (?:text|paragraph) (?:in|to) the (?:middle|cent(?:er|re))",
    alignright=r"(?:move|set|push) the (?:text|paragraph) to the right",
    bullets=r"(?:make|start|create|turn .* into) (?:a |an )?list\b",
    picture=r"(?:add|attach|place|insert|choose) (?:a |an |some )?(?:picture|image|photo)s?|(?:open|see|browse|show) (?:the |my )?(?:photo |picture |image )?gallery",
    table=r"(?:add|create|place) a table",
    camera=r"(?:take|make|capture) (?:a |an |the )?(?:new )?(?:photo|picture|screenshot|snapshot)|search (?:with|using|by) (?:a |an )?(?:image|picture|photo)",
    video=r"(?:start|begin|join|make) (?:a |the )?(?:video|meeting)|(?:record|film) (?:a |the )?(?:video|screen|clip)|screen recording",
    mic=r"(?:speak|talk|say) |(?:record|use) (?:my |your |the |a )?(?:voice|sound|audio)|search by speaking|with (?:my |your )?voice",
    sound=r"(?:mute|silence|turn (?:on|off|up|down)|adjust|change|raise|lower|increase|decrease) (?:the )?(?:sound|audio|volume|music)|(?:make .*)?(?:louder|quieter)|(?:hear|listen to) ",
    play=r"(?:start|begin|resume|watch|continue) (?:the |this |playing |watching )*(?:video|music|song|clip|playback|film|movie|trailer|episode|slideshow|podcast)",
    pause=r"(?:stop|halt|interrupt|hold) (?:the |this |playing )*(?:video|music|song|clip|playback|animation|slideshow|carousel)",
    fullscreen=r"(?:use|fill|cover) (?:the )?(?:whole|entire|complete|full) (?:screen|display|monitor)|(?:video|map|image|view) (?:as )?(?:large|big) as possible|fit .* (?:to|into) the (?:window|screen)",
    help=r"(?:get|find|open|ask for|look for|show) (?:some |the |more )?(?:help|support|assistance|documentation)|learn how",
    info=r"(?:see|show|get|view|read|open|find) (?:the |more |some |further |additional )*(?:information|info|details|properties)\b|(?:learn|find out) more about",
    lock=r"(?:check|see|view|show) .*(?:secur|certificate|connection|site information)|(?:protect|lock) (?:the |this )",
    filter=r"(?:narrow|restrict|limit|refine|filter) (?:down )?(?:the |these |my )?(?:\w+ )?(?:results|list|items|entries|selection|search|products|table)|show only ",
    sort=r"(?:order|arrange|reorder|rearrange) (?:the |these )?(?:\w+ )?(?:results|list|items|entries|files|products|rows)|(?:order|arrange) .* by ",
    grid=r"(?:as|in|to) (?:a |the )?(?:grid|tiles|tile view|thumbnails|large icons|big icons)|(?:see|open|show) (?:all |the )?(?:google |other )?apps$",
    list=r"(?:as|in|to) (?:a |the )?(?:list|details|detail view|compact view)\b|layout of the (?:list|files|folder)",
    calendar=r"(?:pick|choose|select|set|enter|change) (?:a |an |the |my )?(?:\w+ )?(?:date|day)|(?:see|open|view) (?:the |my )?(?:schedule|appointments|agenda)|month view",
    clock=r"(?:see|show|open|view) (?:the |my |recent |browsing )*(?:history|recent)|(?:set|pick|choose|change) (?:a |the )?(?:time|delay|timer|duration)|(?:earlier|previous) (?:versions|searches|visits)",
    globe=r"(?:change|switch|set|choose|pick) (?:the |to )?(?:\w+ )?(?:language|region|country)|translate|in another language|(?:open|visit) the website",
    location=r"(?:find|show|see|get) (?:me |out )?(?:where|directions|the way|the route|the address|my position)|(?:cent(?:er|re)|zoom) .*(?:where i am|my position)|get directions",
    heart=r"(?:like|love) (?:the |this )|say (?:that )?(?:i|you) (?:like|love)|(?:add|save) .*to (?:my |the )?(?:wish ?list|liked)",
    thumbup=r"(?:mark|rate|vote) .*(?:good|helpful|useful|positive|up)\b|(?:give|leave) (?:a )?positive",
    comment=r"(?:write|leave|add|post|read|see|view|show) (?:a |an |the |new )?(?:comments?|reply|replies|remark|chat|conversation)|(?:start|open) (?:a |the )?(?:chat|conversation)",
    folder=r"(?:browse|open|see|show|look through) (?:the |my |local )*(?:files|folders|documents|directory)\b",
    start=r"open (?:the )?(?:windows |main )menu of windows|(?:see|open|show) (?:the |all )?(?:installed )?(?:programs|apps) of windows",
    taskview=r"(?:see|show|view|switch between) (?:all )?(?:the |my )?(?:open |running )(?:windows|apps|programs)|virtual desktops?",
    desktop=r"(?:hide|minimi[sz]e) all (?:the )?(?:open )?windows|(?:see|go to|uncover) the desktop",
    sidebar=r"(?:show|hide|open|close|collapse|expand) (?:the |this )?(?:left |right |navigation )?(?:side ?bar|side ?panel|navigation pane|navigation panel)",
    extensions=r"(?:manage|see|open|show|view) (?:the |my |browser |installed )*(?:extensions|add-?ons|plugins)",
    theme=r"(?:switch|change|toggle|turn|use) .*(?:dark|light|bright|night)(?:er)?\b.*|(?:dark|light|night) (?:mode|theme|colou?rs?|appearance|look)|colou?r scheme",
    layers=r"(?:change|choose|switch) (?:the )?(?:map|base) (?:type|style|layer|view)|satellite",
    link=r"(?:add|insert|copy|create|get) (?:a |an |the )?(?:web |hyper)?(?:link|url|address)",
    pin=r"(?:keep|make|stay|always) .*(?:on top|in front|above|in the foreground|visible)|(?:fix|attach|pin) .*(?:to|on) ",
    eye=r"(?:see|show|reveal|display|hide|make .* visible) (?:the |my )?(?:typed |entered |hidden )?(?:password|preview)|preview (?:the|this)",
    code=r"(?:see|view|show|open) (?:the )?(?:source|html|code|developer)",
    rss=r"(?:subscribe|news feed)",
)
assert set(P) <= set(KEYS)
RULES = [(KEYS.index(k), re.compile(r"(?:\b|^)(?:"+v+")", re.I)) for k, v in P.items()]


def purpose(text):
    """Concept index for a purpose sentence, or None. The longest match wins."""
    s = " ".join(text.casefold().split()).rstrip(".!")
    if len(s.split()) < 3 or not VERB.search(s) or re.search(r"""(?:^|\s)['"‘“„].+?['"’”]""", s):
        return None
    hits = [(-len(m[0]), i) for i, r in RULES if (m := r.search(s))]
    return min(hits)[1] if hits else None
