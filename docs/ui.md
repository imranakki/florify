# Florify web UI

One page served by the FastAPI app at `/`. Plain HTML, CSS and JavaScript in `web/`, no build step.

## Design read

A one-page bouquet maker for students, demo audiences and gift senders, in an elegant boutique-florist style. Energy 1 to 2 (quiet, refined), rhythm 2 (a consistent grid with deliberate breaks: the lead flower card spans the row), motion 2 (the wrapped bouquet blooms in slowly and the emotion bars grow once, nothing loops except the loading petals).

## Decisions and reasons

| Decision | Reason |
|---|---|
| Cream background, leaf green, hairline borders | A boutique florist on paper: calm, with room around every flower |
| One muted rose accent, on the main button and the stem counts only | The eye lands on the action and on the quantities, nowhere else |
| Fraunces at a light weight for headings, "flowers" in italic green | Refined serif with a Victorian echo; the italic word is the one signature touch in the headline |
| The message box uses the display serif | Writing feels like a handwritten card, not a form field |
| Nunito Sans for body text | Round and friendly at small sizes |
| Fonts served from `web/fonts/` | Docker runs offline; no third-party font requests |
| Florist tag cards with a string hole | The repeated identity motif: every flower is labeled like a shop tag |
| Lead flower card spans the full row | The flower with the most stems carries the bouquet, so the card gets the most room |
| Wrapped bouquet: real flower cut-outs in shaded kraft paper with a thin satin ribbon | Shows the result as a real bouquet before any reading; stems disappear into the paper like real wrapping |
| Shadow only around the cut-out petals | Marks overlap and depth; every other surface stays flat |
| Cards show a two-line reason and the top cited meaning, the rest on "Read more" | Scannable at a glance, with the full reasoning one tap away |
| Example messages as a quiet list with hairlines | Suggestions, not buttons competing with the main action |
| Hatched bars for "aimed", solid for "delivered", numbers printed | Color is never the only signal; works in grayscale and for color-blind readers |
| Light theme default with a dark toggle | No strong reason for a fixed theme, so both work and the choice is saved |
| No prices on the page | No real price data exists yet |

## Contrast (WCAG AA, measured with `contrast-check.py`)

| Pair | Ratio |
|---|---|
| Ink #2B2420 on cream #FFF8F1 | 14.50 |
| Muted #6B5A52 on cream | 6.22 |
| Muted #6B5A52 on blush #FBE9E4 | 5.57 |
| White on leaf #2F6B4F | 6.29 |
| White on rose #9A4A40 | 6.13 |
| Rose #9A4A40 on card #FFFCF8 | 5.99 |
| Ink #2B2420 on card #FFFCF8 | 14.92 |
| Dark: ink #F5ECE6 on #1E1A17 | 14.83 |
| Dark: muted #C2B2A8 on card #241F1B | 7.95 |
| Dark: #1E1A17 on rose #E3A598 | 8.31 |
| Dark: rose #E3A598 on card | 7.85 |
| Dark: leaf #8FD0AA on card | 9.15 |

Swatch labels use dark ink on light swatch colors and white on dark ones.

## States

- Empty: three example messages, each filling the box on click.
- Loading: the button reads "Arranging your bouquet", and a status panel says what is happening.
- Errors: a blank message is caught before sending; API validation errors become plain sentences; an impossible request says which limits to loosen; a server or network failure says so.
- Notices: a mainly hostile message gets no bouquet, an explanation and a one-click rewrite; a message wishing harm gets a refusal; a message suggesting distress gets a kind note with the 988 helpline and no flowers.

## Photos

133 of 140 flower and color combinations have a photo from Wikimedia Commons, chosen by hand after checking species and color on contact sheets. Licenses: CC0, public domain, CC BY or CC BY-SA. Credits (author, license, source) are in `web/images/credits.csv`, shown under each bouquet and in each flower's details. The other 7 combinations had no correctly colored free photo and show a labeled color swatch. Choices: `data/raw/manual/image_choices.csv`; search queries: `data/raw/manual/image_queries.csv`; tool: `src/flower_images.py`.

The bouquet drawing uses cut-outs of the same photos: `src/flower_cutouts.py` removes the background with BiRefNet-lite (via `rembg`), keeps only solid flower regions and softens the edge. 122 cut-outs passed review; 11 were rejected (bees cut out instead of flowers, scattered fragments) and listed in `data/raw/manual/cutout_rejects.csv`. Credits note the edit, as CC BY-SA requires.

## Checked before delivery

- Headless Chrome at 1366 and 390 px, light and dark: no horizontal overflow, no broken images.
- In-page frames at 320, 390, 768 and 1024 px: no overflow; every control at least 44 px tall (hidden checkboxes use their 44 px labels).
- Keyboard: skip link, visible focus ring on every control, details dialog opens with focus on Close and closes with Escape.
- Clicked through: example buttons fill the message; submit shows loading then the bouquet; "Sources and details" opens the dialog; theme toggle switches and remembers; blank message shows the inline error; 0 stems shows the validation message; "i hate you" shows the notice and its rewrite button.
- `prefers-reduced-motion` turns off the bloom animation, the growing bars and the loading petals.
