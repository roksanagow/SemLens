# Tutorial refresh — completed 29 November 2026

Updated `screenshots/07-data.png` and `screenshots/15-discover.png` from the
current app. Both now show Upload files with TXT, DOCX, CSV and TSV support.
Updated the data/discover captions and cursor positions in `scenes.json`, then
rebuilt the composition, captions, transcript and final MP4. The landing page
uses these same refreshed screenshots.

Rendered 2 changed chunks and reused 16 cached chunks. Video remains 6:49,
1920 × 1080 at 24 fps, with 9,816 frames, 40 captions and 18 chapters.
Runtime, layout and contrast checks passed; full video decoding passed.
Application validation from the preceding change: 273 tests passed, plus real
mixed-format browser uploads in both Analysis and Discover.

All requested work is saved locally. Nothing has been committed or published.
Keep `.render-cache/` (ignored by Git) for future section-only renders.
There is no unfinished implementation or rendering step.

Suggested commit message for all pending changes:

```text
Add TF-IDF context words, sense filters, DOCX uploads and tutorials

- Unify TXT/DOCX/CSV/TSV imports across Analysis and Discover
- Refresh guides and add a modular tutorial video with an animated cursor
```

For future local rendering, `/tmp/semlens-video-tools/render-cursor.sh` sets up
the installed Node, Chrome and FFmpeg paths. Portable setup instructions are in
`README.md` in this directory. This progress note can be omitted from the commit.
