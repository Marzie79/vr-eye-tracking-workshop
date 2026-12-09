![Workshop Roadmap](roadmap.png)

# VR Eye-Tracking Workshop: Slides

Slides for a 2-hour workshop (in Persian) on the HTC VIVE Focus Vision headset and eye tracking:

**آشنایی با سرافزار واقعیت مجازی مجهز به ردیاب چشم و مراحل اجرای مطالعات توجه دیداری**

The deck walks through a full eye-tracking study, from the basics to the data. Its running example is a VR visual search task built in Unity.

Presenters: Fereshteh, Hanieh and Marzieh.

## Open the slides

There are two versions:

| File | For | Notes |
|---|---|---|
| `index.html` | Presenters | Needs the `images/`, `videos/` and `fonts/` folders next to it. Has speaker notes (N) and practice mode (P). |
| `workshop-slides-standalone.html` | Sharing with participants | One file (about 31 MB) with all pictures, videos and fonts inside. No speaker notes. Works offline. |

Open either file in Chrome or another modern browser. No server or internet is needed.

| Key | Action |
|---|---|
| ← / Space | Next slide |
| → | Previous slide |
| T | Light / dark mode |
| N | Show / hide speaker notes |
| P | Practice mode (notes and timing beside the slide) |
| Click a picture | Full screen (Esc to close) |

## Workshop parts

| # | Part | Presenter |
|---|---|---|
| 1 | Brain methods, headset, eye-tracking basics | Fereshteh |
| 2 | Experiment design: the visual search task | Hanieh |
| 3 | Building the task in Unity (OpenXR, C#, AOI, gaze ray) | Marzieh |
| 4 | Running the study with a participant, live demo | Hanieh |
| 5 | Data logging and data quality | Marzieh |
| 6 | Heatmap, scanpath, models, summary, Q&A | Hanieh |

## Folder contents

```
index.html                        the slides (presenter version)
workshop-slides-standalone.html   the slides in one file (participant version)
images/             screenshots and pictures used in the slides
images/brain/       brain-method photos (Wikimedia Commons)
images/analysis/    task scene, heatmap and scanpath pictures
videos/             the two videos played in the slides
fonts/              Vazirmatn font (works offline)
colab/heatmap/      Python + data to rebuild the heatmap picture in Google Colab
colab/scanpath/     Python + data to rebuild the scanpath picture in Google Colab
```

## Rebuild the heatmap and scanpath pictures

1. In Google Colab, upload `colab/heatmap/heatmap.ipynb` (or `colab/scanpath/scanpath.ipynb`).
2. Choose Runtime › Run all.
3. When asked, select all the files of that folder.

The notebooks use simulated data (`EyeTracking_SledgeHammer.csv`), not data from real participants.

## Credits

- Brain-method photos: Wikimedia Commons (CC licenses).
- Font: [Vazirmatn](https://github.com/rastikerdar/vazirmatn) (OFL).
- Videos: HTC VIVE (official product video) and a short eye-tracking video from YouTube. They are included for teaching use only.
