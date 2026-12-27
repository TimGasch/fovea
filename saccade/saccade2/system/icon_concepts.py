"""Symbol concepts. key | OS-Atlas name (full match) | wording in an instruction | example wordings.
Name patterns label training crops. Wording patterns read instructions. No v2 text was used. The a+c failure list was known when the wordings were written."""
import re
from .refine import clean

RAW = r"""
search | search|web search|perform search|find|suche|suchen|zoeken|rechercher|search button|submit search | magnif\w+|search (?:icon|button|symbol)|(?:run|start|submit|perform) (?:the |a )?search | the magnifying glass icon;the search icon
close | close|x|schließen|close dialog|dismiss|close tab | (?:x|cross|close) (?:icon|button|symbol|mark)|^(?:the )?(?:small )?x (?:at|in|on)|close (?:the|this) \w+|dismiss | the X button;the close icon
minimize | minimize|minimieren | minimi[sz]e|dash button | the minimize button
maximize | maximize|maximieren | maximi[sz]e | the maximize button
restore | restore|restore down | restore (?:the |this )?(?:down|window|button)|(?:window|its) .*(?:previous|former|original) size|two overlapping squares | the restore down button
plus | new tab|add|add tab|zoom in|increase|plus|\+|create new|new | plus (?:icon|button|sign|symbol)|zoom in|new (?:browser )?tab|\badd (?:a|an|new)\b | the plus icon;the plus button
minus | zoom out|decrease|minus|- | minus (?:icon|button|sign|symbol)|zoom out | the minus button
back | back|go back|previous page|zurück | back (?:arrow|button|icon)|left arrow|arrow (?:pointing )?left|go back|previous page | the back arrow;the left arrow icon
forward | forward|go forward|vorwärts | forward (?:arrow|button|icon)|right arrow|arrow (?:pointing )?right|go forward | the forward arrow;the right arrow icon
refresh | refresh|reload|refresh \(f5\)|reload this page|aktualisieren | refresh|reload|circular arrow | the refresh icon;the circular arrow icon
next | next|next slide|next page|weiter|next image | (?:show|go to) the next|next (?:arrow|slide|image|picture|page)|right chevron | the next arrow button
previous | previous|previous slide|prev|previous image | (?:show|go to) the previous|previous (?:arrow|slide|image|picture)|left chevron | the previous arrow button
scrollup | line up|row up|page up|scroll up|back to top|scroll to top | (?:up|upward) arrow|up chevron|(?:back|return|scroll).* top of the page | the small up arrow
scrolldown | line down|row down|page down|scroll down | down(?:ward)? arrow|down chevron | the small down arrow
tray | notification chevron|show hidden icons|show hidden icons show hidden icons | hidden (?:tray |system )?icons|tray (?:arrow|chevron|overflow) | the hidden icons arrow in the taskbar
menu | menu|main menu|open navigation menu|navigation menu|toggle navigation|navigation|menü|open menu | hamburger|three (?:horizontal )?(?:lines|bars)|(?:main|navigation|site) menu | the hamburger menu icon
dots | more options|more|more actions|settings and more|more options menu|see more|customize and control google chrome | (?:three|3) (?:vertical |horizontal )?dots|ellipsis|more (?:options|actions)|(?:further|additional) (?:options|actions|commands) | the three dots icon;the more options button
settings | settings|open settings|preferences|options|einstellungen | gear|cog(?:wheel)?|settings (?:icon|button)|open (?:the )?settings | the gear icon;the settings icon
home | home|homepage|startseite|accueil|go to home | house|home (?:icon|button)|(?:home|start) ?page | the house icon;the home icon
star | favorites|add this page to favorites|bookmark this tab|add to favorites|favorite|bookmark|star|starred | star (?:icon|button|symbol)|bookmark|favou?rite | the star icon;the bookmark icon
bell | notifications|alerts|benachrichtigungen|action center.* | bell|notifications? (?:icon|button)|(?:open|show).*notifications | the bell icon;the notifications icon
user | account|profile|my account|sign in|log in|login|user|personal profile|personal|you|profile picture | (?:user|person|profile|account) (?:icon|button|picture|avatar)|avatar|log ?in|sign in | the person icon;the profile icon
cart | cart|shopping cart|basket|warenkorb|cart cart|view cart|bag | (?:shopping )?(?:cart|basket|bag) | the shopping cart icon
mail | mail|email|e-mail|send email|inbox | envelope|(?:e-?)?mail (?:icon|button|symbol) | the envelope icon
phone | phone|call|telephone|call us | (?:phone|telephone) (?:icon|button|receiver|symbol)|handset | the phone icon
trash | delete|trash|remove|recycle bin|löschen|move to trash | trash|bin icon|garbage|delete (?:the |this |icon|button|selected) | the trash can icon
save | save|speichern|save as | floppy|save (?:icon|button)|save (?:the|this|my) (?:file|document|changes|image) | the floppy disk icon;the save icon
undo | undo|can't undo|undo typing|rückgängig | \bundo\b|revert the last | the undo arrow;the undo icon
redo | redo|can't redo|repeat|can't repeat|repeat typing | \bredo\b|repeat the last | the redo arrow
copy | copy|copy to clipboard|kopieren|duplicate | copy (?:icon|button|symbol)|(?:two )?overlapping (?:pages|sheets|documents)|copy .*clipboard | the copy icon
cut | cut|ausschneiden | scissors|cut (?:icon|button|the selection) | the scissors icon
paste | paste|einfügen | clipboard (?:icon|button)|paste (?:icon|button|the) | the clipboard icon
print | print|drucken|print this page | printer|print (?:icon|button|this|the) | the printer icon
share | share|teilen|share this page|send | share (?:icon|button|symbol|this|the) | the share icon
download | download|downloads|herunterladen | download (?:icon|button|arrow|this|the)|arrow into a tray | the download icon
upload | upload|upload file|hochladen | upload | the upload icon
edit | edit|rename|pencil|bearbeiten|pen|draw|brush | pencil|pen (?:icon|tool)|edit (?:icon|button) | the pencil icon
eraser | eraser|clear all formatting|clear formatting | eraser | the eraser icon
fill | shading.*|fill|fill color.*|shape fill.*|fill with color | paint ?bucket|fill (?:tool|bucket|color) | the paint bucket icon
picker | color picker|eyedropper|pick color | eyedropper|pipette|colou?r picker|pick (?:up )?a colou?r | the eyedropper icon
fontcolor | font color.*|text color.* | font colou?r|text colou?r | the font color button
highlight | text highlight color.*|highlight.* | highlighter|highlight colou?r | the highlighter icon
bold | bold|fett | \bbold\b | the bold button
italic | italic|kursiv | italic | the italic button
underline | underline|unterstrichen | underline | the underline button
alignleft | align left|left align | align(?:ed)? (?:the text )?(?:to the )?left|left.align | the align left button
aligncenter | center|align center|centre | cent(?:er|re) (?:the )?text|align(?:ed)? cent(?:er|re) | the center text button
alignright | align right|right align | align(?:ed)? (?:the text )?(?:to the )?right|right.align | the align right button
bullets | bullets|bulleted list|numbering|multilevel list | bullet|numbered list | the bullet list button
picture | pictures|insert picture|images|insert image|stock images|photo|gallery | (?:picture|image|photo) (?:icon|button)|insert (?:a |an )?(?:picture|image) | the picture icon
table | insert table|table | table (?:icon|button)|insert a table | the table icon
camera | camera|take a photo|screenshot|search by image|snip.*|take screenshot|visual search | camera | the camera icon
video | insert video|video|video call|meet now|start a video call | video (?:camera|icon|button) | the video camera icon
mic | microphone|search by voice|voice search|mute|unmute|dictate|voice typing | microphone|voice (?:input|search)|dictat | the microphone icon
sound | volume|speaker.*|mute tab|sound|read aloud.*|audio|speakers.* | speaker|volume|audio (?:icon|button)|sound (?:icon|button) | the speaker icon
play | play|play video|start slideshow|abspielen | play (?:icon|button|the|this)|playback | the play button
pause | pause|pause video|stop | pause | the pause button
fullscreen | full screen|fullscreen|enter full screen.*|toggle fullscreen|full screen \(f\) | full.?screen | the full screen button
help | help|hilfe|get help|help & feedback|support | question mark|help (?:icon|button) | the question mark icon
info | info|information|about|view site information|more info|details | info(?:rmation)? (?:icon|button|symbol) | the information icon
lock | lock|view site information|site information|security|locked | padlock|lock (?:icon|symbol|button) | the padlock icon
filter | filter|filters|filter.* | funnel|filter (?:icon|button) | the filter icon
sort | sort|sort by|sortieren|sort & filter | sort (?:icon|button)|(?:change|set) .*(?:sort|order) | the sort button
grid | grid view|grid|tiles|google apps|app launcher|apps|large icons|all apps | grid (?:icon|button|view)|nine dots|large icons|app launcher | the grid icon
list | list view|list|details view|details | list (?:icon|button|view) | the list view icon
calendar | calendar|date|kalender|date picker|choose date | calendar | the calendar icon
clock | history|clock.*|recent|verlauf|watch later | clock|history (?:icon|button)|recently | the clock icon;the history icon
globe | language|languages|translate|change language|sprache|translate this page | globe|language (?:icon|button)|(?:choose|change|switch) .*language | the globe icon
location | location|my location|your location|show your location|map|directions | location (?:icon|pin|button)|map pin|my (?:current )?location | the location pin icon
heart | like|heart|add to wishlist|wishlist|favourite|love | heart|wish ?list | the heart icon
thumbup | like this|i like this|thumbs up|helpful | thumbs.?up | the thumbs up icon
comment | comment|comments|chat|new comment|messages|open chat | speech bubble|(?:chat|comment) (?:icon|button|bubble) | the speech bubble icon
folder | file explorer.*|open|open folder|folder|new folder | folder (?:icon|symbol|picture)|file explorer | the folder icon
start | start|start button | windows (?:logo|start)|start (?:button|menu) | the Windows logo icon in the taskbar
taskview | task view.* | task view|(?:all|show) open windows | the task view icon
desktop | show desktop | show (?:the )?desktop | the show desktop button
sidebar | sidebar|toggle sidebar|show sidebar|side panel|tab actions menu|collapse sidebar|expand sidebar | side ?(?:bar|panel) (?:icon|button|toggle)|toggle (?:the )?side ?(?:bar|panel) | the sidebar toggle icon
extensions | extensions|erweiterungen | puzzle|extensions (?:icon|button) | the puzzle piece icon
theme | dark mode|light mode|toggle dark mode|switch theme|toggle theme|dark theme|appearance | (?:dark|light)(?:,| and| or|/).*(?:dark|light)|(?:colou?r )?theme|dark mode|moon|sun icon | the dark mode toggle
layers | layers|map layers|layer | layers? (?:icon|button) | the layers icon
link | copy link|insert link|link|hyperlink|insert hyperlink | (?:chain|link) (?:icon|symbol) | the chain link icon
pin | pin|unpin|pin to taskbar|pinned|keep on top|always on top | pushpin|pin (?:icon|button)|on top|above all other windows | the pin icon
eye | show password|preview|view|hide|watch|visibility|show/hide | eye (?:icon|symbol|button)|show (?:the )?password | the eye icon
code | source code|code|developer tools|view source|insert code | angle brackets|code (?:icon|symbol) | the code brackets icon
rss | rss|rss feed|feed | rss | the RSS icon
edge | microsoft edge.* | \bedge\b | the Microsoft Edge icon in the taskbar
chrome | google chrome.*|chrome web store | \bchrome\b | the Chrome icon
store | microsoft store.* | microsoft store | the Microsoft Store icon
outlook | outlook.* | outlook | the Outlook icon
word | word.*running window.*|microsoft word.* | \bword (?:icon|logo) | the Word icon
excel | excel.*|microsoft excel.* | \bexcel\b | the Excel icon
powerpoint | powerpoint.*|microsoft powerpoint.* | powerpoint | the PowerPoint icon
copilot | copilot.* | copilot | the Copilot icon
facebook | facebook|follow on facebook|share on facebook|facebook icon|like us on facebook | facebook | the Facebook icon
twitter | twitter|follow on twitter|share on twitter|x \(twitter\)|tweet | twitter | the Twitter icon
instagram | instagram|follow on instagram|instagram icon | instagram | the Instagram icon
youtube | youtube|follow on youtube|youtube icon|subscribe on youtube | youtube | the YouTube icon
linkedin | linkedin|share on linkedin|follow on linkedin|linkedin icon | linkedin | the LinkedIn icon
pinterest | pinterest|follow on pinterest|share on pinterest|pin it | pinterest | the Pinterest icon
whatsapp | whatsapp|share on whatsapp|contact us on whatsapp | whatsapp | the WhatsApp icon
"""
KEYS, NAMES, WORDS, EXAMPLES = [], [], [], []
for line in RAW.strip().splitlines():
    # Fields are separated by " | ", alternatives inside a field by "|" without spaces.
    k, n, w, e = line.split(" | ")
    KEYS.append(k)
    NAMES.append(re.compile("(?:"+n+")"))
    WORDS.append(re.compile("(?:"+w+")"))
    EXAMPLES.append(e.split(";"))
CUT = re.compile(r"\b(?:next to|beside|left of|right of|above|below|under|between|near|at|in|on|from|of)\b")


def label(name):
    """Concept index of an accessibility name, or None."""
    s = " ".join(name.casefold().split())
    s = re.sub(r"\s*(?:\((?:ctrl|alt|shift|win|f\d+)[^)]*\)|- \d+ running windows?)$", "", s).rstrip(". ")
    for i, p in enumerate(NAMES):
        if p.fullmatch(s):
            return i
    return None


def read(text):
    """Concept index asked for by an instruction, or None. The earliest wording wins."""
    s = " ".join(text.casefold().split())
    if re.search(r"""(?:^|\s)['"‘“„].+?['"’”]""", s):
        return None
    hits = [(m.start(), -len(m[0]), i) for i, p in enumerate(WORDS) if (m := p.search(s))]
    if not hits:
        return None
    start, _, i = min(hits)
    cut = CUT.search(s, 4)
    # Words after the first relation describe a neighbour, not the target.
    return i if not cut or start <= cut.start() or not re.search(r"\b(?:icon|button|arrow|symbol)\b", s[:cut.start()]) else None
