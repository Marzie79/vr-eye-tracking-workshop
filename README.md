# VR Eye-Tracking Workshop

A Persian-language workshop on eye tracking for visual-attention research in virtual reality, using a visual-search task built in Unity for the HTC VIVE Focus Vision.

**آشنایی با سخت‌افزار واقعیت مجازی مجهز به ردیاب چشم و مراحل اجرای مطالعات توجه دیداری**

[![Workshop roadmap](roadmap.png)](index.html)

**Presenters:** Fereshteh, Hanieh, and Marzieh

## Slides

- [Open the presenter slides](index.html) — requires the `images/`, `videos/`, and `fonts/` folders beside the file. Includes speaker notes (`N`) and practice mode (`P`).
- [Download or open the standalone slides](workshop-slides-standalone.html) — a single offline-ready file with media and fonts included. It does not include speaker notes.

Open the slides in Chrome or another modern browser. No server or internet connection is needed after the files are downloaded.

| Key | Action |
|---|---|
| ← / Space | Next slide |
| → | Previous slide |
| T | Light / dark mode |
| N | Show / hide speaker notes |
| P | Practice mode (notes and timing beside the slide) |
| Click a picture | Full screen (Esc to close) |

## Workshop outline

| # | Part | Presenter |
|---|---|---|
| 1 | Brain methods, headset, and eye-tracking basics | Fereshteh |
| 2 | Experiment design: the visual-search task | Hanieh |
| 3 | Building the task in Unity (OpenXR, C#, AOI, gaze ray) | Marzieh |
| 4 | Running the study with a participant, live demo | Hanieh |
| 5 | Data logging and data quality | Marzieh |
| 6 | Heatmap, scanpath, models, summary, and Q&A | Hanieh |

## Repository contents

```
index.html                        Presenter slides
workshop-slides-standalone.html   Offline participant version
images/                           Screenshots and pictures used in the slides
videos/                           Videos used in the slides
fonts/                            Vazirmatn font for offline use
colab/heatmap/                    Notebook and data for the heatmap example
colab/scanpath/                   Notebook and data for the scanpath example
```

## Rebuild the heatmap and scanpath examples

1. Upload `colab/heatmap/heatmap.ipynb` or `colab/scanpath/scanpath.ipynb` to Google Colab.
2. Choose **Runtime → Run all**.
3. When prompted, select all files from the corresponding folder.

The notebooks use simulated data (`EyeTracking_SledgeHammer.csv`), not data from real participants.

## Credits

- Brain-method photos: Wikimedia Commons (CC licenses).
- Font: [Vazirmatn](https://github.com/rastikerdar/vazirmatn) (OFL).
- Videos: HTC VIVE (official product video) and a short eye-tracking video from YouTube. Included for teaching use.
