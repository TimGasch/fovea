"""Resolve a described action to an existing label; require corroborating visual evidence."""
import re
from .refine import clean
from .icon_memory import action
from . import spans
rules=[
 ('close tab',r'close.*tab|tab.*close'),
 ('close',r'close (?:this |the |current |active )*(?:window|dialog|app|panel)|dismiss|cross mark|x (?:at|icon|button)|exit (?:the |this )?app'),
 ('minimize',r'minimi[sz]e|hide.*window|send.*taskbar|horizontal (?:line|dash).*title'),
 ('restore down',r'restore.*(?:window|size)|overlapping squares'),
 ('maximize',r'maximi[sz]e|enlarge.*window|window.*fill.*screen'),
 ('new tab',r'new (?:browser )?tab|another tab|plus.*tab'),
 ('zoom in',r'zoom in|increase.*zoom|magnify.*view'),
 ('zoom out',r'zoom out|decrease.*zoom'),
 ('back',r'go back|previous page|return.*(?:previous|last)|left.*arrow|arrow.*left'),
 ('forward',r'go forward|right.*arrow|arrow.*right|next page'),
 ('refresh|reload',r'reload|refresh|circular arrow|load.*again'),
 ('favorites|bookmark this tab',r'star (?:icon|button|symbol)|bookmark|favou?rites'),
 ('history',r'history|recently visited|clock icon'),
 ('navigation menu|menu|main menu',r'hamburger|three (?:horizontal )?(?:bars|lines)|navigation menu|site menu'),
 ('more options|more actions|settings and more|more',r'(?:three|3) (?:vertical |horizontal |stacked )?dots|ellipsis|overflow|additional (?:options|actions)|more (?:options|actions)'),
 ('settings|preferences',r'gear|cog|settings|preferences|configure'),
 ('home|homepage',r'house|home ?page|go home|main page'),
 ('search|perform search|find',r'magnif(?:ying|ier)|perform.*search|submit.*search|search (?:icon|button)|find (?:a |an )?(?:item|product)|search (?:this|the) (?:site|page)'),
 ('help',r'question mark|help|assistance'),
 ('profile picture|user profile|google account',r'avatar|user (?:icon|profile)|my account|profile picture'),
 ('notifications',r'bell|notifications|alerts'),
 ('cart|expand cart',r'shopping (?:bag|cart|basket)|my cart|view.*basket'),
 ('login|log in|sign in',r'sign in|log ?in|access.*account'),
 ('contact|contact us',r'get in touch|contact (?:the|us|support)|reach out'),
 ('about us|about',r'about (?:the |this )?(?:company|organization|business|us)|who we are'),
 ('download',r'download|save.*device'),
 ('upload',r'upload'),
 ('delete|remove',r'trash|delete|recycle bin|remove.*(?:item|selection)'),
 ('save',r'floppy disk|save (?:this |the )?(?:file|document|changes)|store.*changes'),
 ('undo',r'undo|reverse.*(?:last|change)'),
 ('redo',r'redo|repeat.*last'),
 ('copy',r'copy|overlapping (?:pages|documents)|duplicate.*selection'),
 ('cut',r'scissors|cut.*selection'),
 ('paste',r'paste|insert.*clipboard'),
 ('share',r'share'),
 ('bold',r'bold|thicker.*text'),
 ('italic',r'italic|slant.*text'),
 ('underline',r'underline|line under.*text'),
 ('start',r'windows (?:logo|start)|start menu'),
 ('file explorer',r'file explorer|folder.*taskbar|browse.*files'),
 ('task view',r'task view|virtual desktops|all open windows'),
 ('my location',r'my (?:current )?location|locate me'),
 ('play',r'play (?:the |this )?(?:video|media|audio)|start playback|play button'),
 ('pause',r'pause|stop playback'),
 ('full screen',r'full ?screen'),
 ('filter',r'filter (?:icon|button)|funnel'),
 ('language settings',r'language|globe icon'),
 ('extensions',r'puzzle (?:piece|icon)|extensions'),
 ('google apps|app launcher',r'app launcher|nine dots|apps grid'),
 ('next',r'next (?:slide|image|item)'),
 ('previous',r'previous (?:slide|image|item)')
]
patterns=[(s.split('|'),re.compile(r'\b(?:'+rx+r')\b')) for s,rx in rules]
brands='facebook twitter instagram pinterest youtube linkedin telegram whatsapp tiktok excel powerpoint outlook chrome word'.split()

def keys(prompt):
    text=clean(prompt)
    if re.search(r"""['"“‘].+?['"”’]""",prompt):return []
    if len(text.split())<2:return []
    subject=re.split(r'\b(?:next to|beside|left of|right of|above|below|under|between|near|adjacent to)\b',text)[0]
    for name in brands:
        if re.search(r'\b'+name+r'\b',subject) and re.search(r'\b(?:logo|icon|social|follow|taskbar)\b',subject):
            return [name]
    for aliases,rx in patterns:
        if rx.search(subject):
            return [] if action(prompt) in aliases else aliases
    return []

def resolve(icons,ocr,text):
    names=keys(text)
    if not names:return None
    if spans.locate(ocr,text):return None
    for name in names:
        if name in icons.bank:
            point=icons.locate(name)
            if point:return point
    if not re.search(r'\b(?:icon|logo|symbol|glyph)\b',text,re.I):
        for name in names:
            point=spans.locate(ocr,name)
            if point:return point
    return None
