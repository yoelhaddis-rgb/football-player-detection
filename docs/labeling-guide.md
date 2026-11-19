# Zelf 30 beelden labelen

Je tekent zelf vakjes (boxes) om de spelers op 30 beelden uit de voetbalclips. Later vergelijken we jouw vakjes met de officiële labels. Zo zien we hoe goed een mens en een model het eens zijn.

**Belangrijk: open de officiële labels (`data/eval/gt_official.json`) NIET voordat je klaar bent.** Anders is de vergelijking niet eerlijk. De taken die je importeert bevatten ook geen officiële vakjes.

## Hoe lang duurt het?

Reken op 2 tot 4 minuten per beeld, dus ongeveer 1 tot 2 uur voor alle 30. Je mag pauzeren. Je werk wordt bewaard in Label Studio. Klaar is: alle 30 beelden hebben een ingediend resultaat (Submit).

## Wat teken je?

| Wat je ziet | Label |
| --- | --- |
| Speler van een team (veldspeler) | `player` |
| Keeper | `goalkeeper` |
| Scheidsrechter en assistent-scheidsrechters (grensrechters) | `referee` |

Regels:

- Teken een vakje om elke speler en keeper waarvan het lichaam **minstens gedeeltelijk zichtbaar** is.
- Maak het vakje **strak** om het zichtbare lichaam, inclusief armen en benen. Geen ruimte over, maar ook niets afsnijden.
- Een speler die half achter een ander staat: teken alleen om het stuk dat je **ziet**.
- Een speler die door de rand van het beeld wordt afgesneden: teken om het zichtbare deel, tot aan de rand.
- Geen vakje voor: de bal, toeschouwers, trainers, wissels en spelers op de bank, reclameborden of cameramensen.

## Drie lastige gevallen

1. **Een groep spelers die over elkaar heen staat.** Begin bij de speler die het best zichtbaar is. Teken daarna elke volgende speler om alleen zijn zichtbare deel. Zie je van iemand alleen nog een stukje been of een hoofd, dan telt dat nog als zichtbaar. Zie je echt niets van het lichaam, dan sla je hem over.
2. **Heel kleine spelers ver weg.** Zoom in (scrollwiel of de zoomknoppen). Kun je een lichaam herkennen, dan krijgt hij een vakje. Is het alleen een vlekje waarvan je niet zeker bent dat het een mens is, dan sla je het over. Beslis snel en ga door.
3. **Wie is keeper of scheidsrechter?** Een keeper draagt meestal een andere kleur dan beide teams. Een scheidsrechter draagt vaak zwart of een felle kleur en loopt tussen de spelers. Twijfel je tussen `player` en `goalkeeper`: kijk of hij bij het doel staat en anders gekleed is. Lukt het echt niet, kies de meest waarschijnlijke en ga door. Niet blijven hangen.

Tip: kies een vaste volgorde, bijvoorbeeld van links naar rechts. Dan mis je minder spelers.

## Label Studio starten

Label Studio staat in een aparte omgeving (versie 1.23.2), buiten de projectmap. Opnieuw installeren kan zo:

```sh
python3 -m venv /Users/yh/.t3/projects/forward-football/.venv-labelstudio
/Users/yh/.t3/projects/forward-football/.venv-labelstudio/bin/pip install label-studio==1.23.2
```

1. Ga in de terminal naar de projectmap. Alle commando's hieronder starten vanuit deze map:

   ```sh
   cd /Users/yh/.t3/projects/forward-football
   ```

   Maak de bestanden klaar (eenmalig, en alleen als `data/manual` nog niet bestaat; bij jou staat hij er al):

   ```sh
   python3 -m football_audit.labeling select
   python3 -m football_audit.labeling prepare
   ```

   `prepare` kopieert de 30 beelden naar `data/manual/images` en schrijft `data/manual/tasks.json` en `data/manual/label_config.xml`.

2. Start Label Studio. Deze twee variabelen zijn nodig zodat de beelden worden getoond:

   ```sh
   export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
   export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data/manual"
   /Users/yh/.t3/projects/forward-football/.venv-labelstudio/bin/label-studio start --port 8089
   ```

   De browser opent op <http://localhost:8089>. Maak de eerste keer een account aan (dat blijft lokaal op je computer). Stoppen doe je later met Ctrl+C in dit venster.

3. Maak een project: **Create Project** en geef het een naam, bijvoorbeeld `Handmatig 30 beelden`.
4. Tabblad **Labeling Setup**: kies **Custom template**, kies **Code**, plak de volledige inhoud van `data/manual/label_config.xml` en klik **Save**. Je ziet nu drie labels: `player`, `goalkeeper`, `referee` (sneltoetsen 1, 2 en 3).
5. Tabblad **Data Import** (of **Import** in het project): sleep `data/manual/tasks.json` erin en klik **Import**. Je ziet 30 taken.
6. Geef Label Studio toestemming om de beelden te lezen. Zonder deze stap zie je een kapot plaatje (getest met versie 1.23.2). Ga naar **Settings → Cloud Storage → Add Source Storage**, kies **Local files** en vul bij **Absolute local path** in: `/Users/yh/.t3/projects/forward-football/data/manual/images`. Zet **Treat every bucket object as a source file** uit en klik **Add Storage**. Klik daarna **niet** op **Sync Storage**, want dan krijg je 30 dubbele taken.
7. Open een taak en controleer dat het beeld zichtbaar is. Zie je nog steeds een kapot plaatje, dan zijn de twee variabelen uit stap 2 niet gezet. Stop Label Studio en start opnieuw vanuit de projectmap.
8. Klik op een taak en teken: kies een label (toets 1, 2 of 3) en sleep een vakje. Klik **Submit** na elk beeld. Dien elk beeld maar één keer in.

## Exporteren als je klaar bent

1. Ga naar de takenlijst van het project en klik **Export**.
2. Kies **JSON** (de gewone, dus niet `JSON-MIN`) en klik **Export**. Bewaar het bestand als `data/manual/export.json`.
3. Zet het om naar het formaat van de officiële labels:

   ```sh
   python3 -m football_audit.labeling convert data/manual/export.json
   ```

   Dit schrijft `data/manual/gt_yoel.json` (blijft lokaal, wordt niet gecommit). Staat er een fout, bijvoorbeeld een onbekend label, een ontbrekend beeld of een beeld zonder vakjes, dan zegt het commando precies welk beeld. Heeft een beeld echt niemand, voeg dan `--allow-empty` toe.

Pas **daarna** mag je de officiële labels openen en vergelijken.
