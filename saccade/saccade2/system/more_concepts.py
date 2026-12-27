"""Second vocabulary of symbols, used only where icon_concepts finds no concept.
key | OS-Atlas names (tidied, full match) | wording | examples | Segoe MDL2 codes | codicon names | Unicode names in Segoe UI Symbol
Written from general knowledge of user interfaces and OS-Atlas training names. No v2 text was used."""
import re
from . import icon_concepts as old

RAW = r"""
indent | increase indent|indent | increase (?:the )?indent|indent (?:icon|button|more)|move .*(?:text|paragraph) (?:in|further right) | the increase indent button | E291 |  |
outdent | decrease indent|outdent | (?:decrease|reduce) (?:the )?indent|outdent|move .*(?:text|paragraph) (?:out|further left) | the decrease indent button | E290 | |
justify | justify|distributed | justif\w+|distribute(?:d)? text | the justify button | | |
strike | strikethrough | strike ?through|crossed.out (?:letters?|text|ab)|line through (?:the )?text | the strikethrough button | EDE0 | |
subscript | subscript | subscript|small 2 below | the subscript button | | |
superscript | superscript | superscript|small 2 above | the superscript button | | |
linespacing | line and paragraph spacing|line spacing | (?:line|paragraph) spacing | the line spacing button | | |
growfont | grow font|increase font size | (?:increase|grow|enlarge|bigger|larger) (?:the )?(?:font|text)(?: size)?|(?:font|text) (?:size )?(?:bigger|larger) | the increase font size button | E8E8 | |
shrinkfont | shrink font|decrease font size | (?:decrease|shrink|reduce|smaller) (?:the )?(?:font|text)(?: size)?|(?:font|text) (?:size )?smaller | the decrease font size button | E8E7 | |
borders | borders|bottom border | borders? (?:icon|button)|cell borders | the borders button | | |
formatpainter | format painter | paint ?brush|format painter|(?:copy|transfer) (?:the )?formatting|brush icon | the paintbrush icon;the format painter button | | | lower left paintbrush
textbox | draw horizontal text box|text box|vertical text box | text ?box (?:icon|button|tool)|insert (?:a )?text ?box|(?:letter|capital) (?:a|t) in a (?:box|frame|square) | the text box button | | |
shapes | shapes|insert shapes | shapes? (?:icon|button|gallery)|insert (?:a )?shape | the shapes button | | |
rectangle | rectangle|rectangle rounded corners|slice | (?:rectangle|square) (?:icon|shape|tool|button|outline)|draw (?:a )?(?:rectangle|square) | the rectangle shape | E71A E739 | primitive-square | white square;black square
oval | oval | (?:oval|circle|ellipse) (?:icon|shape|tool|button|outline)|draw (?:a )?(?:oval|circle|ellipse) | the oval shape;the circle icon | EA3A EA3B EC14 | circle-large circle-large-filled | white circle;black circle
triangle | isosceles triangle | triang\w+ (?:icon|shape|tool|button)|draw (?:a )?triangle | the triangle shape | E879 E878 EDDB | triangle-up | white up-pointing triangle;black up-pointing triangle
lineshape | line|curve|arc | (?:straight |diagonal )?line (?:shape|tool)|draw (?:a )?(?:straight )?line|curve (?:tool|shape) | the line tool | E8AD | |
chart | insert chart|chart|insert column or bar chart|recommended charts|insert statistic chart|insert combo chart | (?:bar|column) (?:chart|graph)|chart (?:icon|button)|graph icon|insert (?:a )?chart|statistics icon|analytics icon | the bar chart icon |  | graph | bar chart
piechart | insert pie or doughnut chart | pie (?:chart|graph|icon) | the pie chart icon | EB05 | pie-chart |
linechart | insert line or area chart | (?:line|area|trend) (?:chart|graph)|rising (?:line|arrow)|trend(?:ing)? (?:icon|arrow|line) | the line chart icon | EAFC E9D2 | graph-line | chart with upwards trend
equation | equation | equation|formula icon|\bpi (?:icon|symbol|sign) | the equation button | | |
omega | symbol | omega|insert (?:a )?(?:special )?symbol|special characters? | the omega symbol icon | | | ohm sign
spelling | spelling and grammar check.*|spell check.* | spell(?:ing)?.?(?:check\w*)?|proofread\w*|abc (?:with|and|check).* | the spelling check icon | F87B | | ballot box with script x
sortup | sort a to z | (?:sort )?a to z|ascending | the sort A to Z button | | |
sortdown | sort z to a | (?:sort )?z to a|descending | the sort Z to A button | | |
percent | percent style|percent | percent\w* | the percent button | E94C | percentage |
thumbdown | dislike|dislike this video|i dislike this|feedback dislike | thumbs?.?down|dislike | the thumbs down icon | E8E0 | thumbsdown thumbsdown-filled | thumbs down sign
translateicon | show translate options|translator | translat\w+ (?:icon|button|symbol)|(?:a|letter a) and (?:a )?(?:chinese|japanese|asian) (?:character|letter) | the translate icon | E8C1 F2B7 | |
medal | microsoft rewards|rewards|awards | medal|rewards?|ribbon badge|award (?:icon|badge)|rosette | the rewards medal icon | EB95 | verified | military medal;sports medal
trophy | | trophy|(?:winner'?s |golden? )cup | the trophy icon | | | trophy
wallet | wallet|payment methods|credit card | wallet|credit ?card|(?:bank|payment) card | the wallet icon;the credit card icon | E8C7 | credit-card | credit card
tag | shopping in microsoft edge|this site has coupons.*|shopping.*|tags|labels|price | (?:price |blue |label )?tag (?:icon|button|symbol)|price tag|label icon|coupons? | the price tag icon | E8EC | tag | label
split | split screen|close split screen|tabs in split screen | split (?:screen|view|window|editor)\w*|side by side | the split screen icon |  | split-horizontal split-vertical |
collections | collections | collections? (?:icon|button) | the collections icon |  | |
essentials | browser essentials | browser essentials|heart ?(?:beat|rate|pulse)|pulse (?:icon|line)|heart with a (?:pulse|line) | the heartbeat icon | E95E E9D9 | pulse |
workspaces | workspaces | workspaces? | the workspaces icon | | |
reader | enter immersive reader|read mode|reading view | (?:immersive )?reader|open book|book (?:icon|symbol|button)|reading (?:mode|view) | the open book icon | E736 E82D | book | open book
library | library | (?:books? on (?:a )?shelf|bookshelf|library) (?:icon|button)?|row of books | the library icon | E8F1 | library | books
shield | protect sheet|protect workbook|security|adblock.* | shield | the shield icon | EA18 E83D E730 | shield workspace-trusted | shield
key | google password manager|passwords? | (?:golden? |small )?key (?:icon|symbol)|passwords? (?:icon|manager) | the key icon | E8D7 E192 | key | key
flag | report.*|flag | \bflag (?:icon|button|symbol)?|report (?:icon|button) | the flag icon | E7C1 EB4B E81B | report | triangular flag on post;waving black flag
gift | gift cards?|gifts?|donate | gift|(?:wrapped )?present (?:icon|box) | the gift icon | F133 | gift | wrapped present
bulb | tell me.*|tips|ideas?|editor suggestions | (?:light ?)?bulb|lamp icon|tips? icon|idea icon | the light bulb icon | E82F EA80 | lightbulb | electric light bulb
bolt | flash fill|quick actions? | lightning|(?:flash|bolt) (?:icon|symbol)|thunder ?bolt | the lightning bolt icon | E945 | symbol-event | high voltage sign
flame | trending|hot | flame|fire (?:icon|symbol) | the flame icon | ECAD | flame | fire
cloud | mostly cloudy|cloudy|cloud|onedrive.* | cloud (?:icon|symbol|button)?|onedrive | the cloud icon | E753 | cloud | cloud
sun | mostly sunny|sunny|brightness | \bsun(?:ny)?\b|brightness | the sun icon | E706 E793 | color-mode | black sun with rays;white sun with rays
moon | | (?:crescent )?moon|night (?:mode|light) | the moon icon | E708 | | crescent moon;last quarter moon
thermometer | temperature | thermometer|temperature icon | the thermometer icon | E9CA | | thermometer
droplet | precipitation|humidity | (?:water |rain ?|ink )?drop(?:let)?\b(?! ?down) (?:icon|symbol)? | the water drop icon | EB42 | | droplet
leaf | | \bleaf\b|\bleaves\b|plant icon | the leaf icon | E8BE | | leaf fluttering in wind
wrench | tools|manage | wrench|spanner|tools? icon | the wrench icon | E90F EC7A | tools | wrench;hammer and wrench
sliders | customize|adjust.*|quality settings|equalizer | sliders? (?:icon|symbol)|equali[sz]er|(?:two|three) (?:horizontal )?sliders | the sliders icon | E9E9 | settings | level slider;control knobs
paperclip | attach.*|add attachment|office clipboard file | paper ?clip|attach(?:ment)? (?:icon|button|a file|files?)?|attach (?:a |the )?(?:file|document) | the paperclip icon | E723 | attach | paperclip
smiley | emoji.*|smilies|insert emoji|add emoji | smil(?:e|ey|ing)\w*|emoji|emoticon|happy face|laughing face | the smiley face icon | E76E E899 ED54 | smiley | white smiling face;smiling face with open mouth;grinning face
headphones | | head ?(?:phones?|set) | the headphones icon | E7F6 E95B | | headphone
music | music|show more music | (?:music(?:al)?|eighth) ?(?:notes?|icon|symbol)|notes? icon with music | the music note icon | EC4F E8D6 E189 | music | eighth note;beamed eighth notes;musical note
film | film|movies?|videos | film(?:strip)? (?:icon|strip|roll|reel)|movie icon|clapper\w* | the film strip icon | E8B2 | | film frames;clapper board
monitor | tv|this pc|desktop view|system|display | (?:computer |desktop )?(?:monitor|screen|display|computer|pc|tv|television) (?:icon|symbol)|computer screen icon | the monitor icon | E7F4 E977 E7FB | vm | television
laptop | | laptop|notebook computer | the laptop icon | E7F8 E770 | | personal computer
mobile | mobile|phone link|app available.*|open in app|send to your devices | (?:smart|mobile |cell ?)phone (?:icon|symbol)?|(?:mobile|tablet) (?:icon|device) | the smartphone icon | E8EA E70A | device-mobile | mobile phone
keyboardicon | keyboard shortcuts|show shortcuts|touch keyboard.* | keyboard | the keyboard icon | E765 E92E EC31 | record-keys | keyboard;wired keyboard
mouseicon | | (?:computer )?mouse (?:icon|symbol)|cursor icon|(?:mouse )?pointer (?:icon|tool)|arrow cursor|select(?:ion)? (?:tool|arrow) | the mouse pointer icon | E8B0 E962 | inspect | north west black arrow;three button mouse
handicon | | \bhand (?:icon|tool|symbol)|pan tool|pointing finger | the hand icon | E815 | | raised hand;white up pointing index
wifi | network.*|wi-?fi.*|internet access | wi-?fi|wireless|network (?:icon|symbol|connection)|internet (?:icon|connection) | the Wi-Fi icon | E701 EC3F | | 
bluetooth | bluetooth.* | bluetooth | the Bluetooth icon | E702 EC41 | |
battery | power status.*|battery.* | battery | the battery icon | E83F E859 EBAA EBA6 E856 | | battery
power | power|shut down | power (?:icon|button|symbol|off)|shut ?down | the power button | E7E8 | | power symbol
car | cars | \bcar (?:icon|symbol)|driving (?:icon|directions)|vehicle icon | the car icon | E804 E811 EA8B EC47 | | automobile;oncoming automobile
plane | airplane with solid fill|flights?|airplane mode | (?:air|aero)?plane\b(?! mode button)|flights? icon|aircraft | the airplane icon | E709 EB4C | | airplane
busicon | | \b(?:bus|train|tram|transit|subway) (?:icon|symbol) | the bus icon | E806 E7C0 EB47 EB4D | | bus;train;metro
walk | | walking (?:icon|person|man|figure)|pedestrian|(?:running|hiking) (?:icon|person|man) | the walking person icon | E805 E726 | | pedestrian
bike | | bi(?:ke|cycle)|cycling icon | the bicycle icon | | | bicycle;bicyclist
coffee | | coffee|(?:tea ?)?cup (?:icon|symbol)|mug icon | the coffee cup icon | EC32 | coffee | hot beverage
food | restaurants? | fork and knife|knife and fork|cutlery|restaurants? icon|food icon | the fork and knife icon | | | fork and knife;fork and knife with plate
bed | hotels? | \bbed (?:icon|symbol)|hotels? icon | the bed icon | | | bed;hotel
building | organi[sz]ation | building|office icon|skyscraper | the building icon | E731 EC06 EC07 |  | office building
bank | | bank (?:icon|symbol|building)|columns building|museum icon | the bank icon | E825 EC08 | | bank;classical building
briefcase | jobs?|careers? | brief ?case|suit ?case|jobs? icon | the briefcase icon | E821 EB4E | briefcase | briefcase
graduation | learn|education | graduation|(?:mortar|academic).*(?:board|cap|hat)|education icon | the graduation cap icon | E7BE | mortar-board | graduation cap
news | news|articles? | news ?(?:paper)?(?: icon)? | the newspaper icon | | | newspaper;rolled-up newspaper
document | new document|blank document|documents?|file|new file|notes? | (?:blank |empty |sheet of )?(?:document|file|paper|page|sheet) (?:icon|symbol)|note ?(?:pad)? icon|sticky note | the document icon | E7C3 E8A5 E729 E70B | file file-code new-file note | page facing up;document;empty document;note
archive | archive|add folder zip | archive|(?:storage )?box (?:icon|symbol)|package (?:icon)?|\bzip\b|(?:cardboard|open) box | the archive box icon | E7B8 | archive package file-zip | package
database | data types|database | database|(?:stacked )?cylinder | the database icon | | database |
bug | run and debug|debug|report a bug | \bbug\b|debug|beetle|insect | the bug icon | EBE8 | bug debug debug-alt | bug;lady beetle
robot | | robot|chat ?bot|\bbot icon | the robot icon | E99A | hubot robot | robot face
sparkles | generate.*|ask ai.*|ai.* | sparkles?|(?:four.pointed |shining )stars?|\bai (?:icon|button)|magic (?:icon|button) | the sparkle icon | | sparkle sparkle-filled | sparkles
wand | magic select|auto ?fix | (?:magic )?wand | the magic wand icon | | wand |
rocket | launch | rocket | the rocket icon | F3AD | rocket | rocket
hourglass | | hour ?glass|loading icon | the hourglass icon | |  | hourglass;hourglass with flowing sand
stopwatch | timer | stop ?watch|timer (?:icon|symbol|button)?|countdown | the stopwatch icon | E916 | watch | stopwatch;timer clock
alarm | alarms?.* | alarm (?:clock|icon|symbol)? | the alarm clock icon |  | | alarm clock
compass | explore|reset bearing to north | compass|explore icon|navigation arrow | the compass icon |  | compass |
mapicon | maps?|google maps|3d map | (?:folded )?map (?:icon|symbol) | the folded map icon | E826 | map | 
stopicon | stop|stop listening | stop (?:icon|button|symbol|the (?:video|recording|playback|music))|(?:solid |filled )square | the stop button | E71A E73B E978 | debug-stop stop-circle | black square for stop
record | record.*|start recording | record(?:ing)? (?:icon|button|symbol)|(?:start|begin) (?:a |the )?recording|red (?:dot|circle) | the red record button | E7C8 EC43 | record circle-filled | black circle for record
skipnext | next track|seek forward.*|skip forward.* | (?:next|skip) (?:track|song)|skip (?:forward|icon|button)|fast.?forward | the next track button | E893 EB9D | debug-continue | black right-pointing double triangle with vertical bar;black right-pointing double triangle
skipprev | previous track|seek back.*|skip back.* | previous (?:track|song)|skip back\w*|rewind | the previous track button | E892 EB9E | debug-reverse-continue | black left-pointing double triangle with vertical bar;black left-pointing double triangle
shuffle | shuffle.* | shuffle|(?:two )?cross(?:ed|ing) arrows|random (?:icon|order) | the shuffle icon | E8B1 | | twisted rightwards arrows
repeat | repeat all|loop|turn on repeat | repeat (?:icon|button|the (?:song|track|playlist))|loop(?:ing)? (?:icon|button)? | the repeat icon | E8EE E8EB E8ED | | clockwise rightwards and leftwards open circle arrows
mute | mute|muted|sound off | (?:crossed.out|muted|silenced) (?:speaker|sound|volume)|speaker (?:with|and) (?:a |an )?(?:x|cross|line|slash).* | the muted speaker icon | E74F | mute | speaker with cancellation stroke
check | accept|accept change|submit|done|ok|mark as.*|to do list.* | check ?mark|tick (?:mark|icon|symbol|button)?|check (?:icon|symbol) | the check mark icon | E73E E8FB E930 E73A | check pass pass-filled check-all | check mark;heavy check mark;white heavy check mark
warning | errors?|warnings?|problems.* | warning|exclamation (?:mark|point)?|caution|alert triangle | the warning triangle icon | E7BA E814 E783 | warning | warning sign;exclamation mark
block | block|block authors | prohib\w+|(?:no.entry|ban(?:ned)?|block(?:ed)?) (?:icon|sign|symbol)|circle with a (?:line|slash|diagonal).* | the prohibition sign icon | E871 | circle-slash | no entry sign;prohibited sign
unlock | unlock|unlocked | (?:open|unlocked) (?:pad)?lock|unlock | the open padlock icon | E785 | unlock | open lock
fingerprint | | finger ?print | the fingerprint icon | E928 | |
people | people|members|community|participants|our team|team|groups?|creators | (?:two |three |several )?(?:people|persons|users|team|group|contacts) (?:icon|symbol|button)|group of (?:people|persons) | the people icon | E716 E902 EBDA | organization | busts in silhouette
adduser | invite.*|add (?:people|user|friend|account|contact).*|create your google account | (?:person|user) (?:with|and) (?:a )?plus|(?:add|invite) (?:a |an |new )?(?:users?|persons?|people|friends?|contacts?|members?) | the add person icon | E8FA | person-add |
contactcard | contacts?|address book | contact card|(?:id|business) card|address book|badge icon | the contact card icon | E779 E780 | | 
qrcode | qr code.*|create qr code.* | \bqr\b.* | the QR code icon | ED14 | |
external | open in new tab|open in new window|open link in new tab|go to publisher s site|open original | external link|arrow (?:out of|leaving) (?:a |the )?(?:box|square)|opens? .*in (?:a )?new (?:tab|window)|pop.?out | the external link icon | E8A7 E8AD | link-external | north east arrow
collapseicon | collapse the ribbon|collapse all|collapse | collapse (?:all|icon|button|the .*)|fold (?:icon|all) | the collapse icon | E73F E92C | collapse-all fold screen-normal |
expandicon | expand|expand all|expand cart | expand (?:all|icon|button|the .*)|unfold | the expand icon | E740 E92D | expand-all unfold |
moveicon | move.*|drag.* | (?:four.way|four.headed|move|drag) (?:arrows?|icon|handle|cross)|drag handle|six dots|gripper | the move icon | E7C2 E759 | gripper move |
swap | swap from and to languages|swap.* | swap|exchange (?:icon|button)|(?:two )?opposite arrows|arrows (?:pointing )?(?:in )?(?:both|opposite) (?:ways|directions)|(?:left.right|double.headed) arrow | the swap arrows icon | E8AB E8CB | arrow-swap arrow-both | rightwards arrow over leftwards arrow;left right arrow
crop | crop.* | \bcrop\w* | the crop icon | E7A8 | |
rotate | rotate.* | rotat\w+ | the rotate icon | E7AD E89E E8B4 | | anticlockwise open circle arrow
ruler | size and position | rulers?|measur\w+ | the ruler icon | ECC6 ED5E EB3C | symbol-ruler | straight ruler;triangular ruler
palette | themes|theme colors|customize this page|variants|paint | palette|colou?r (?:wheel|palette|circle)|rainbow (?:wheel|circle|colou?r\w*) | the color palette icon | E790 | symbol-color | artist palette
zoomfit | zoom to fit|fit|fit to window|zoom 100 | fit (?:to |the )?(?:the )?(?:window|page|screen|width|canvas)|zoom to fit|actual size|100 ?% zoom | the fit to window button | E9A6 | |
gamepad | gaming|microsoft start gaming|arcade|games | game ?(?:pad|controller)|joystick|controller icon|games? icon | the game controller icon | E7FC | game | video game;joystick
calculatoricon | calculator.* | calculator | the calculator icon | E8EF | | pocket calculator
branch | source control|merge requests.*|branch.* | (?:git )?branch(?:es)?|source control|(?:pull|merge) requests? (?:icon)?|fork(?:ing)? (?:icon|symbol) | the source control branch icon | EA3D | source-control git-merge git-pull-request repo-forked |
terminal | terminal.*|command prompt.*|toggle panel | terminal|command (?:line|prompt)|console (?:icon)?|(?:powershell|cmd) icon | the terminal icon | E756 | terminal terminal-powershell terminal-cmd |
send | send|send message|submit message | paper (?:air)?plane|send (?:icon|button|arrow|the|a|this|my) | the send button | E724 E725 | send | black rightwards arrowhead
reply | reply.*|post comment | repl(?:y|ies)|respond\b | the reply icon | E97A E8CA | reply | leftwards arrow with hook
quote | quote.*|insert quote | quot(?:e|ation) (?:icon|marks?|button) | the quote icon | E9B1 E9B2 E90A | quote | left double quotation mark;heavy double turned comma quotation mark ornament
hash | channels? | hash ?(?:tag)?|number sign|pound sign | the hash icon | | symbol-numeric | number sign
at | mentions?.* | \bat (?:sign|symbol|icon)|@|mention (?:icon|button)? | the @ icon | E910 | mention | commercial at
dollar | donate now|currencies.*|accounting number format|finance|pricing | dollar|(?:money|currency|coins?) (?:icon|sign|symbol) | the dollar icon |  | | dollar sign;heavy dollar sign;money bag
megaphone | what s new|advertise|announcements? | mega ?phone|loud ?speaker horn|announcement icon | the megaphone icon | E789 EC24 | megaphone | cheering megaphone;public address loudspeaker
target | target|goals? | target|bull'?s.?eye|cross ?hairs?|concentric circles | the target icon | E81D | target | direct hit;bullseye
accessibility | accessibility|check accessibility|open toolbar accessibility tools|toggle high contrast | accessib\w+|(?:person|figure) (?:in a circle|with (?:out)?stretched arms)|wheelchair | the accessibility icon | F:E776 | | wheelchair symbol
hideeye | hide|hide password|hide menu | (?:crossed.out|slashed|closed) eye|eye (?:with|and) (?:a )?(?:line|slash|cross).*|hide (?:the )?password | the crossed out eye icon | ED1A | eye-closed |
captions | captions subtitles|captions|subtitles.*|captions.* | (?:closed )?caption\w*|subtitles?|\bcc (?:icon|button) | the closed captions button | E7F0 | |
pilcrow | show hide editing marks | pilcrow|paragraph (?:mark|symbol|sign)|formatting marks|editing marks | the paragraph mark icon | | | pilcrow sign
textcase | change case|text effects and typography | (?:change |upper|lower).?case|\baa (?:icon|button)|capital and small a | the change case button | E8D2 | case-sensitive text-size |
vscode | visual studio code | visual studio(?: code)?|vs ?code | the Visual Studio Code icon | | vscode |
github | github|github github x | git ?hub|octocat|cat silhouette | the GitHub icon | | github github-alt github-inverted |
google | google|share on google.*|google plus|googleplus | google (?:icon|logo|button|\+|plus)|(?:colou?rful |letter )g (?:icon|logo) | the Google icon | | |
telegram | telegram|share on telegram | telegram | the Telegram icon | | |
tiktok | tiktok | tik ?tok | the TikTok icon | | |
reddit | reddit|share on reddit | reddit | the Reddit icon | | |
tumblr | tumblr|share on tumblr | tumblr | the Tumblr icon | | |
skype | skype | skype | the Skype icon | | |
vimeo | vimeo | vimeo | the Vimeo icon | | |
vk | vk|vkontakte|share on vk | \bvk(?:ontakte)?\b | the VK icon | | |
viber | viber | viber | the Viber icon | | |
wechat | wechat | we ?chat | the WeChat icon | | |
spotify | spotify | spotify | the Spotify icon | | |
messenger | messenger|facebook messenger|gorgias live chat messenger|button to launch messaging window | messenger | the Messenger icon | | |
discord | discord | discord | the Discord icon | | |
xing | xing | \bxing\b | the Xing icon | | |
flickr | flickr | flickr | the Flickr icon | | |
notion | notion | \bnotion\b | the Notion icon | | |
"""
KEYS, NAMES, WORDS, EXAMPLES, SEGOE, CODICON, UNICODE = [], [], [], [], [], [], []
for line in RAW.strip().splitlines():
    f = [a.strip() for a in re.split(r" \|(?= |$)", line)]
    assert len(f) == 7, (len(f), line)
    KEYS.append(f[0])
    NAMES.append(re.compile("(?:"+f[1]+")") if f[1] else None)
    WORDS.append(re.compile("(?:"+f[2]+")"))
    EXAMPLES.append(f[3].split(";"))
    SEGOE.append(f[4].split())
    CODICON.append(f[5].split())
    UNICODE.append([a for a in f[6].split(";") if a])
CUT = re.compile(r"\b(?:next to|beside|left of|right of|above|below|under|between|near|at|in|on|from|of)\b")
OLD = len(old.KEYS)
ALL = old.KEYS+KEYS


def label(name):
    """Index of a tidied name, or None."""
    s = " ".join(name.casefold().split())
    for i, p in enumerate(NAMES):
        if p is not None and p.fullmatch(s):
            return i
    return None


def first(text, words):
    """Earliest, then longest match that starts a word: (start, -length, index), or None."""
    hits = []
    for i, p in enumerate(words):
        for m in p.finditer(text):
            if m[0].strip() and (m.start() == 0 or not (text[m.start()-1].isalnum() and m[0][0].isalnum())):
                hits.append((m.start(), -len(m[0].strip()), i))
                break
    return min(hits, default=None)


def read(text, new=True):
    """Index into ALL asked for by an instruction, or None. A new concept replaces an old one only if it reads the same
    words more precisely ('crossed out eye' instead of 'eye'). Quoted names are not symbols."""
    s = " ".join(text.casefold().split())
    if re.search(r"""(?:^|\s)['"‘“„].+?['"’”]""", s):
        return None
    a, b = first(s, old.WORDS), first(s, WORDS) if new else None
    if a and b:
        same = b[0]-b[1] > a[0] and (b[0], b[1]) < (a[0], a[1])
        a, b = (None, b) if same else (a, None)
    if not (a or b):
        return None
    start, _, i = a or b
    i += 0 if a else OLD
    cut = CUT.search(s, 4)
    return i if not cut or start <= cut.start() or not re.search(r"\b(?:icon|button|arrow|symbol)\b", s[:cut.start()]) else None


def read_old(text):
    """Only the old concepts, but matches have to start a word."""
    return read(text, False)
