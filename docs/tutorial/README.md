# SemLens tutorial video

A 6 minute 49 second captioned walkthrough of the app, using screenshots of the
built-in Guardian “bubble” example. An animated pointer with a red dot guides
attention, and a red ring marks clicks as the captured app state changes.
The MP4 has on-screen captions and no
narration. The landing page embeds it and links to the accessible HTML transcript.

The nine financial annotations used to demonstrate the filter are illustrative,
not a representative annotated sample or published semantic-change finding.
Screenshot capture uses temporary SemLens storage and does not alter saved user work.

## Edit and render

- `scenes.json`: step titles, instructions, caption text, timing and screenshot crops.
  App sections include cursor waypoints; interactive demonstrations pair clicks
  with captures of the resulting state.
- `screenshots/`: captures of the actual app used by the page and video.
- `../../scripts/build_tutorial.py`: writes `index.html`, captions, chapter timings and the transcript.
- `../../scripts/render_tutorial.py`: renders changed sections and assembles the MP4.
- `index.html`: the editable HTML/GSAP composition for HyperFrames.
- `semlens-tutorial.mp4`: the rendered 1920 × 1080 video at 24 fps.
- `poster.png`: the opening frame, refreshed when the renderer assembles the video.

From this folder, with Node 22+, Python 3.10+, Chrome and FFmpeg installed:

```sh
npm install
npm run build
npm run check
npm run render
```

## Change one section

The video is rendered as **18 cached chunks**, identified by the `id` fields in
`scenes.json`. Edit a section's captions, instructions or screenshot, then run:

```sh
npm run sections                              # Show section IDs and cache status
npm run render                               # Render changes, reuse other chunks
npm run render -- --section context-words     # Limit work to this section
npm run render -- --section save --force      # Explicitly re-render this section
```

Chunks live in `.render-cache/`, outside version control. Keep that directory
between edits. Cache keys include the section's script, screenshot, crop and
timing, plus the shared builder and dependencies. If a duration changes, sections
whose overall progress-bar timing changes are refreshed too. Shared design
changes refresh all chunks. A fresh checkout renders all sections once.

FFmpeg joins the finished chunks without re-encoding them, preserving their
quality. The renderer checks resolution, frame rate and frame count before
replacing the final MP4. The combined file contains chapter markers; the page
also includes a chapters track and links from the transcript.

To use existing executables, HyperFrames accepts `HYPERFRAMES_BROWSER_PATH`,
`HYPERFRAMES_FFMPEG_PATH` and `HYPERFRAMES_FFPROBE_PATH`. Set
`HYPERFRAMES_NO_TELEMETRY=1` or `DO_NOT_TRACK=1` to opt out of its telemetry.
The authored composition uses local screenshots and the bundled GSAP script;
HyperFrames may prepare/cache its own runtime or fonts on first use.
The section renderer also accepts `HYPERFRAMES_BIN` for a specific CLI executable.

No HeyGen account, remote rendering or uploaded corpus text is needed for this
local workflow. The CLI is pinned in `package.json`. See
[HyperFrames](https://github.com/heygen-com/hyperframes) for its tools and licence.
GSAP retains its licence header in `assets/gsap.min.js`; its upstream README is
included alongside it.

The walkthrough uses real screenshots with an animated cursor layered over them.
A section can have a `frames` array. Each frame names an `image` from
`screenshots/`, a `crop` rectangle and an `at` time in seconds relative to the
section. The first frame starts at zero. Without explicit times, use one frame
per caption. Optional `highlights` add numbered tutorial outlines. Rectangles
use `[x, y, width, height]` in the original 1440 × 1050 capture.

A section's `cursor` array defines the pointer path. Each event has an arrival
`at` time and a `point: [x, y]` in the source screenshot, plus optional `click`,
`scroll` or `move` (movement duration, in seconds). Times can also be
`{"caption": 1, "offset": 2}` for two seconds into the second caption. Coordinates
are mapped through the crop, including letterboxing. A click uses the frame
immediately before its arrival; use `frame` to explicitly choose a frame index.
Align the result frame's `at` with the click's `at`. Hover demonstrations work
similarly, without a click pulse. Only show a click when its resulting state is
captured; otherwise use the pointer to guide attention.

For example, opening a menu at four seconds uses:

```json
"frames": [
  {"at": 0, "image": "before", "crop": [350, 0, 1050, 910]},
  {"at": 4, "image": "menu-open", "crop": [350, 0, 1050, 910]}
],
"cursor": [
  {"at": 2, "point": [1318, 48]},
  {"at": 4, "point": [1318, 48], "click": true}
]
```

Cursor moves, click rings and frame changes all use the same seekable GSAP
timeline, so each section renders independently and reproducibly.

Rebuild after changing the script, and recapture affected screens after changing
the interface. Editing any frame image invalidates its section's cached video.
The transcript's time links are generated from the same caption timing as the
video.
