"""High-precision control lookup. Abstain on ambiguous OCR or unsupported types."""
import re
from .refine import clean

def guided(text,ocr,size):
    w,h=size
    q=text.casefold().strip()
    if not re.search(r'\b(button|field|bar|box|dropdown|menu|tool|input|tab|link|item|option|selector|key|group|ribbon|panel|header|chip|card|tile|row|entry|checkbox|label)\b',q):
        return None
    if re.search(r'\b(?:right|left|upper|lower|top|bottom) (?:end|edge) of\b',q) and not re.search(r'\b(?:plus|minus)\b',q):
        return None
    words=[((l+r)/2,(t+b)/2,b-t,s.strip(),clean(s)) for (l,t,r,b),s,c in ocr
           if c>=.42 and 0<=l<r<=w and 0<=t<b<=h and s.strip()]
    def one(items):
        pts={(int(x),int(y)) for x,y,*_ in items}
        return pts.pop() if len(pts)==1 else None
    if re.search(r'\b(address|url|location) bar\b',q):
        return one(a for a in words if a[1]<h*.32 and re.match(r'^(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}(?:/|$)',a[3],re.I))
    if 'zoom' in q:
        if re.search(r'\b(plus|minus)\b',q):
            signs=('+','⊕','＋') if 'plus' in q else ('−','-','⊖')
            return one(a for a in words if a[3] in signs and (a[1]>h*.7 or 'bottom' not in q and 'status' not in q))
        if re.search(r'\b(box|field|dropdown|selector)\b',q):
            return one(a for a in words if re.fullmatch(r'\d{1,4}\s*%',a[3]) and ('bottom' not in q or a[1]>h*.7))
    if 'version' in q and re.search(r'\b(dropdown|selector|combo box)\b',q):
        return one(a for a in words if re.fullmatch(r'v?\d+\.\d+(?:\.\d+)?',a[3]))
    if re.search(r'\btext tool\b',q):
        return one(a for a in words if a[3]=='A' and a[1]<h*.35)
    quote=re.search(r"""(?:^|\s)['"‘“]([^'"’”]+)['"’”]""",q)
    named=re.match(r"^(?:(?:click(?: on)?|select|press|choose) )?(?:the )?(?:(?:green|blue|red|white|black|small|large) )?(.+?) (?:button|field|box|tab|menu item|item|link|chip|tile|card|entry|option|row|checkbox|key|tool|dropdown|label)\b",q)
    if not (quote or named):return None
    if quote and re.search(r'\b(?:above|below|left of|right of|under|next to|beside|between|near)\b',q[:quote.start()]):return None
    name=clean((quote or named)[1])
    if len(name)<2 or (not quote and name in ('close','plus','minus','back','next','previous','arrow','text','menu','start','home','down','up','left','right')):return None
    matches=[a for a in words if a[4]==name]
    if quote and re.search(r'\b(field|dropdown|input|box|selector)\b',q):
        labels=[a for a in words if ':' in a[3] and clean(a[3].split(':')[0])==name]
        if len(labels)==1:
            x,y,ht,raw,_=labels[0]
            box=next(b for b,s,c in ocr if s.strip()==raw and (b[0]+b[2])/2==x and (b[1]+b[3])/2==y)
            if raw.endswith(':'):
                # Value on the same baseline or a blank control after the label.
                right=sorted(a for a in words if a[0]>box[2] and abs(a[1]-y)<.65*ht)
                if right and right[0][0]-box[2]<12*ht:
                    return int(right[0][0]),int(right[0][1])
                if box[2]+2*ht<w:return int(box[2]+2*ht),int(y)
            else:
                below=[a for a in words if abs(a[0]-x)<6*ht and .8*ht<a[1]-y<2.2*ht]
                if len(below)==1:return one(below)
    if not matches:return None
    if len(matches)==1 and re.search(r'\b(ribbon|group)\b',q) and 'button' in q:
        x,y,ht,_,_=matches[0]
        # A strip of group captions below toolbar icons.
        peers=[a for a in words if abs(a[1]-y)<.45*ht and len(a[4])>=3 and a[4]!=name]
        if peers and 3*ht<y<h*.28 and ('split button' in q or any(abs(a[0]-x)<ht and 1.5*ht<y-a[1]<6*ht for a in words)):
            return int(x),int(y-3*ht)
    if len(matches)>1:
        for cue,accept in [('top|header|ribbon|toolbar',lambda x,y:y<h*.33),('bottom|footer|taskbar',lambda x,y:y>h*.67),('left',lambda x,y:x<w*.4),('right',lambda x,y:x>w*.6)]:
            if re.search(r'\b(?:'+cue+r')\b(?! of)',q):
                matches=[a for a in matches if accept(*a[:2])]
    if not quote and re.search(r'\b(?:left of|right of|above|below|next to|under)\b',name):return None
    return one(matches)

