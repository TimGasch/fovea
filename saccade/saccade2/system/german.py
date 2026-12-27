"""German names of common controls (Windows, browsers, Office, web), written from general knowledge for every concept."""
import re
from .icon_concepts import KEYS

G = dict(
    search=r"suche(?:n)?(?: starten| öffnen)?|suchen nach.*|registerkarten (?:durch)?suchen|websuche|finden|lupe",
    close=r"(?:registerkarte |tab |fenster |dialog |banner |menü )?schlie(?:ß|ss)en|abbrechen|ausblenden|verwerfen|(?:suche |eingabe |text |feld )?(?:leeren|löschen \(x\))|beenden",
    minimize=r"(?:fenster )?minimieren", maximize=r"(?:fenster )?maximieren", restore=r"(?:fenster )?(?:verkleinern|wiederherstellen)|teilbild",
    plus=r"neue[rs]? (?:tab|registerkarte|seite|chat|notiz|element|dokument)|hinzufügen|vergrößern|hineinzoomen|heranzoomen|erstellen|plus|erhöhen",
    minus=r"verkleinern|herauszoomen|minus|verringern", back=r"zurück|eine seite zurück|zur vorherigen seite.*",
    forward=r"vorwärts|weiter(?:leiten)?|vor|eine seite vor", refresh=r"aktualisieren|(?:seite |diese seite )?neu laden|erneut laden|synchronisieren",
    next=r"nächste[rs]?(?: seite| bild| folie| monat| titel)?|weiter", previous=r"vorherige[rs]?(?: seite| bild| folie| monat| titel)?|vorige[rs]?.*",
    scrollup=r"nach oben(?: scrollen| blättern)?|(?:zum )?seitenanfang", scrolldown=r"nach unten(?: scrollen| blättern)?|(?:zum )?seitenende",
    tray=r"(?:ausgeblendete|verborgene) (?:symbole|icons)(?: ein(?:blenden)?| anzeigen)?", menu=r"(?:haupt|navigations)?menü(?: öffnen| anzeigen)?|navigation(?: öffnen| umschalten)?",
    dots=r"(?:weitere|mehr) (?:optionen|aktionen|befehle|informationen|elemente|einstellungen|tools)|mehr(?: anzeigen)?|weiteres|einstellungen und mehr|optionen anzeigen",
    settings=r"einstellungen(?: öffnen)?|optionen|konfiguration|zahnrad|eigenschaften", home=r"start(?:seite)?|zur startseite|home(?:page)?",
    star=r"favoriten?|lesezeichen(?: hinzufügen| setzen)?|(?:diese seite )?zu (?:den )?favoriten hinzufügen|als favorit markieren|merken|stern",
    bell=r"benachrichtigungen?|mitteilungen|glocke|info-?center", user=r"(?:mein |benutzer|persönliches )?(?:konto|profil)|anmelden|einloggen|login|benutzer|registrieren",
    cart=r"(?:zum |in den )?(?:waren|einkaufs)(?:korb|wagen)", mail=r"e-?mail(?: senden| schreiben)?|nachricht senden|posteingang|per e-?mail senden|post",
    phone=r"anruf(?:en)?|telefon|kontakt", trash=r"(?:auswahl |element |datei )?löschen|papierkorb|entfernen|in den papierkorb", save=r"(?:datei |dokument |bild )?speichern(?: unter)?|sichern",
    undo=r"rückgängig(?: machen)?", redo=r"wiederholen|wiederherstellen", copy=r"(?:in die zwischenablage )?kopieren|duplizieren", cut=r"ausschneiden", paste=r"einfügen",
    print=r"drucken", share=r"teilen|freigeben|weitergeben", download=r"(?:datei )?herunterladen|downloads?", upload=r"(?:datei(?:en)? )?hochladen|dateien? auswählen",
    edit=r"bearbeiten|umbenennen|(?:blei)?stift(?:e|werkzeug)?|zeichnen|ändern|schreiben|freihand", eraser=r"radierer|radiergummi|(?:alle )?formatierung(?:en)? löschen",
    fill=r"(?:mit farbe )?(?:aus)?füllen|füll(?:farbe|effekt)|farbeimer|schattierung", picker=r"farb(?:auswahl|wähler)|pipette", fontcolor=r"(?:schrift|text)farbe",
    highlight=r"(?:text)?hervorhebungsfarbe|textmarker|markieren", bold=r"fett", italic=r"kursiv", underline=r"unterstrichen|unterstreichen", alignleft=r"links(?:bündig)?(?: ausrichten)?",
    aligncenter=r"zentrier(?:t|en)", alignright=r"rechts(?:bündig)?(?: ausrichten)?", bullets=r"aufzählung(?:szeichen)?|nummerierung|liste", picture=r"bild(?:er)?(?: einfügen)?|fotos?|galerie",
    table=r"tabelle(?: einfügen)?", camera=r"kamera|foto aufnehmen|bildschirmfoto|bildersuche|ausschneiden und skizzieren|neuer? (?:screenshot|ausschnitt)", video=r"video(?:anruf|aufnahme| einfügen)?|aufzeichnen|bildschirmaufnahme",
    mic=r"mikrofon|diktieren|sprach(?:suche|eingabe)|stummschalten", sound=r"lautstärke|ton|lautsprecher|vorlesen|audio|anhören", play=r"(?:video )?(?:abspielen|wiedergeben)|wiedergabe", pause=r"pause|pausieren|anhalten|stopp",
    fullscreen=r"vollbild(?:modus|ansicht)?|an fenster anpassen", help=r"hilfe|support|unterstützung", info=r"info(?:s|rmation(?:en)?)?|details|über|(?:web)?siteinformationen anzeigen",
    lock=r"(?:web)?site-?informationen(?: anzeigen)?|sicher(?:heit)?|sperren|gesperrt|schloss", filter=r"filter(?:n)?|filter anzeigen", sort=r"sortier(?:en|ung)(?: nach)?",
    grid=r"(?:große|mittelgroße) symbole|kacheln|raster(?:ansicht)?|(?:google.)?apps", list=r"liste(?:nansicht)?|details", calendar=r"kalender|datum(?: auswählen)?", clock=r"verlauf|uhr(?:zeit)?|zuletzt(?: verwendet)?|zeit|verzögerung",
    globe=r"sprachen?(?: ändern| auswählen| wechseln)?|übersetzen|seite übersetzen|sprachumschalter", location=r"standort|(?:mein|eigener) standort(?: anzeigen)?|route(?:nplaner)?|karte|wegbeschreibung", heart=r"gefällt mir|merkzettel|wunschliste|herz",
    thumbup=r"gefällt mir|daumen hoch|hilfreich", comment=r"kommentare?(?: anzeigen| hinzufügen)?|chat|nachrichten?|antworten", folder=r"ordner|neuer ordner|(?:datei-?)?explorer|öffnen|durchsuchen", start=r"start(?:menü|-schaltfläche)?|windows",
    taskview=r"(?:aktive anwendungen|taskansicht)", desktop=r"desktop anzeigen", sidebar=r"(?:seitenleiste|seitenbereich|navigationsbereich)(?: anzeigen| ausblenden| einblenden| umschalten)?", extensions=r"erweiterungen|add-ons",
    theme=r"(?:dunkel|hell|dunkler|heller|nacht)(?:modus| modus|es design)?|design|farbschema|erscheinungsbild", layers=r"ebenen|karten(?:ebenen|typ|ansicht)", link=r"link(?: kopieren| einfügen)?|hyperlink|verknüpfung", pin=r"(?:an)?heften|anpinnen|lösen|immer im vordergrund.*|an (?:taskleiste|start) anheften",
    eye=r"(?:kennwort|passwort) anzeigen|vorschau|anzeigen|ansehen|ansicht", code=r"quell(?:code|text)|code|entwicklertools", rss=r"(?:rss-?)?feed|abonnieren",
    store=r"microsoft store", word=r"microsoft word", chrome=r"google chrome", edge=r"microsoft edge")
assert set(G) <= set(KEYS)
RULES = [(KEYS.index(k), re.compile(v)) for k, v in G.items()]


def german(name):
    """Concept for a whole German name, or None. Names of two concepts stay unread."""
    s = " ".join(name.casefold().split())
    hits = {i for i, r in RULES if r.fullmatch(s)}
    return hits.pop() if len(hits) == 1 else None
