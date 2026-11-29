"""Build the editable HyperFrames composition, captions and transcript.

No model or network calls. Run from any directory with Python 3.10+.
The source screenshots are captured from the app; see docs/tutorial/README.md.
"""
from pathlib import Path
import html
import json
import math
import re
from bisect import bisect_right

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'docs' / 'tutorial'


def timestamp(seconds):
    ms = round(seconds * 1000)
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}'


def demonstration_frame(frame, identity, visible, title):
    """A real app capture with optional tutorial highlights, in source pixels."""
    x, y, width, height = frame['crop']
    highlights = []
    for number, box in enumerate(frame.get('highlights', []), 1):
        left, top, w, h = box
        highlights.append(
            f'<rect x="{left}" y="{top}" width="{w}" height="{h}" rx="6" '
            'fill="none" stroke="#b85a12" stroke-width="4"/>'
            f'<circle cx="{left + 12}" cy="{top}" r="14" fill="#17263c"/>'
            f'<text x="{left + 12}" y="{top + 6}" text-anchor="middle" '
            f'font-family="Arial,sans-serif" font-size="18" font-weight="bold" fill="white">{number}</text>')
    return (f'<svg id="{identity}" viewBox="{x} {y} {width} {height}" role="img" aria-label="{title}" '
            f'style="position:absolute;inset:0;opacity:{int(visible)}">'
            f'<defs><clipPath id="crop-{identity}"><rect x="{x}" y="{y}" width="{width}" height="{height}"/></clipPath></defs>'
            f'<g clip-path="url(#crop-{identity})"><image href="screenshots/{html.escape(frame["image"], quote=True)}.png" '
            f'width="1440" height="1050" data-layout-allow-overflow/>{"".join(highlights)}</g></svg>')


def cue_time(value, cues):
    """Seconds within a section, or an offset from one of its captions."""
    if isinstance(value, dict):
        return cues[value['caption']] + value.get('offset', 0)
    return float(value)


def frame_times(scene, cues, duration):
    frames = scene.get('frames') or [scene]
    if len(frames) != len(cues) and len(frames) > 1 and any('at' not in f for f in frames):
        raise ValueError(f'{scene["id"]}: give each frame an explicit time, or use one frame per caption.')
    times = [cue_time(f.get('at', cues[j] if j < len(cues) else 0), cues) for j, f in enumerate(frames)]
    if times[0] != 0 or any(a >= b for a, b in zip(times, times[1:])) or times[-1] >= duration:
        raise ValueError(f'{scene["id"]}: frame times must start at zero and increase within the section.')
    return frames, times


def screen_point(point, frame):
    """Map a capture pixel to the screen card, including SVG letterboxing."""
    x, y, width, height = frame.get('crop', [0, 0, 1440, 1050])
    px, py = point
    if not (x <= px <= x + width and y <= py <= y + height):
        raise ValueError(f'Cursor point {point} is outside crop {[x, y, width, height]}.')
    scale = min(1344 / width, 790 / height)
    return ((1344 - width * scale) / 2 + (px - x) * scale,
            (790 - height * scale) / 2 + (py - y) * scale)


def animated_cursor(scene, identity, cues, duration, start):
    """A deterministic pointer; clicks and frame changes share the same clock."""
    events = scene.get('cursor', [])
    if not events:
        return '', []
    frames, times = frame_times(scene, cues, duration)
    resolved = []
    for event in events:
        at = cue_time(event['at'], cues)
        if not 0 < at < duration - .5:
            raise ValueError(f'{scene["id"]}: cursor events must fit within the section.')
        # A click lands on the control in the frame BEFORE the resulting change.
        frame = event.get('frame', max(0, bisect_right(times, at - (1e-6 if event.get('click') else 0)) - 1))
        try:
            x, y = screen_point(event['point'], frames[frame])
        except ValueError as exc:
            raise ValueError(f'{scene["id"]}: {exc}') from exc
        resolved.append((at, x, y, event))
    if any(a[0] >= b[0] for a, b in zip(resolved, resolved[1:])):
        raise ValueError(f'{scene["id"]}: cursor events must be in time order.')
    markup = [f'''<div id="{identity}" aria-hidden="true" style="position:absolute;left:0;top:0;width:48px;height:56px;opacity:0;z-index:10;pointer-events:none;transform-origin:12px 12px">
      <svg viewBox="0 0 48 56" style="width:48px;height:56px;overflow:visible"><path d="M12 12 L12 41 L20 34 L26 48 L32 45 L26 32 L39 32 Z" fill="white" stroke="#17263c" stroke-width="2.5" stroke-linejoin="round"/><circle cx="12" cy="12" r="11" fill="#e53835" opacity=".16"/><circle cx="12" cy="12" r="4.5" fill="#e53835"/></svg></div>''']
    first = resolved[0]
    animations = [
        f'tl.set("#{identity}", {{x:{min(1290, first[1] + 100)-12:.3f}, y:{min(730, first[2] + 80)-12:.3f}}}, {start:.3f});',
        f'tl.to("#{identity}", {{opacity:1,duration:.2}}, {start+.55:.3f});',
    ]
    previous = 0
    for n, (at, x, y, event) in enumerate(resolved):
        move = min(event.get('move', 1.15), at - previous - .1)
        if move <= 0:
            raise ValueError(f'{scene["id"]}: leave time between cursor actions.')
        animations.append(f'tl.to("#{identity}", {{x:{x-12:.3f},y:{y-12:.3f},duration:{move:.3f},ease:"power2.inOut"}}, {start+at-move:.3f});')
        if event.get('click'):
            ring = f'{identity}-click-{n}'
            markup.append(f'<div id="{ring}" aria-hidden="true" style="position:absolute;left:{x:.3f}px;top:{y:.3f}px;width:48px;height:48px;margin:-24px 0 0 -24px;border:3px solid #e53835;border-radius:50%;opacity:0;z-index:9;pointer-events:none"></div>')
            animations.append(f'tl.fromTo("#{ring}", {{scale:.3,opacity:.95}}, {{scale:1.25,opacity:0,duration:.65,immediateRender:false,ease:"power2.out"}}, {start+at:.3f});')
            animations.append(f'tl.to("#{identity}", {{scale:.85,duration:.09}}, {start+at:.3f});tl.to("#{identity}", {{scale:1,duration:.12}}, {start+at+.09:.3f});')
        if event.get('scroll'):
            hint = f'{identity}-scroll-{n}'
            markup.append(f'<div id="{hint}" aria-hidden="true" style="position:absolute;left:{max(8,x-95):.3f}px;top:{y+20:.3f}px;padding:5px 9px;border-radius:5px;background:#17263c;color:white;font:18px Arial,sans-serif;opacity:0;z-index:10;pointer-events:none">Scroll ↓</div>')
            animations.append(f'tl.to("#{hint}", {{opacity:1,duration:.15}}, {start+at-.2:.3f});tl.to("#{hint}", {{opacity:0,duration:.25}}, {start+at+1:.3f});')
        previous = at
    animations.append(f'tl.to("#{identity}", {{opacity:0,duration:.25}}, {start+duration-.5:.3f});')
    return ''.join(markup), animations


def build():
    scenes = json.loads((DEST / 'scenes.json').read_text())
    ids = [scene['id'] for scene in scenes]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r'[a-z0-9-]+', name) for name in ids):
        raise ValueError('Section IDs must be unique and use lowercase letters, digits and hyphens.')
    fragments, animations, cues, transcript = [], [], ['WEBVTT\n'], []
    sections, chapters = [], ['WEBVTT\n']
    current = 0.0
    for i, scene in enumerate(scenes):
        durations = [max(7, len(c.split()) / 2.4 + 1) for c in scene['captions']]
        duration = max(scene['duration'], math.ceil(sum(durations)))
        multiplier = duration / sum(durations)
        cues_in_scene = [sum(durations[:j]) * multiplier for j in range(len(durations))]
        start = current
        sections.append({'id': scene['id'], 'title': scene['title'], 'start': start, 'duration': duration})
        chapters.append(f'{timestamp(start)} --> {timestamp(start + duration)}\n{scene["title"]}\n')
        title, action, step = (html.escape(scene[k]) for k in ('title', 'action', 'step'))
        frames = scene.get('frames')
        if frames:
            frames, changes = frame_times(scene, cues_in_scene, duration)
            media = ''.join(demonstration_frame(frame, f'frame-{i}-{j}', j == 0, title)
                            for j, frame in enumerate(frames))
            for j, change in enumerate(changes):
                if j:
                    animations.append(f'tl.set("#frame-{i}-{j-1}", {{opacity:0}}, {start+change:.3f});')
                    animations.append(f'tl.set("#frame-{i}-{j}", {{opacity:1}}, {start+change:.3f});')
        elif scene['image']:
            x, y, width, height = scene.get('crop', [0, 0, 1440, 1050])
            crop = f'{x} {y} {width} {height}'
            media = (f'<svg viewBox="{crop}" role="img" aria-label="{title}">'
                     f'<defs><clipPath id="crop-{i}"><rect x="{x}" y="{y}" width="{width}" height="{height}"/></clipPath></defs>'
                     f'<image href="screenshots/{scene["image"]}.png" width="1440" height="1050" clip-path="url(#crop-{i})" data-layout-allow-overflow/></svg>')
        else:
            code = html.escape(' '.join(scene.get('code', '').split()))
            media = f'<div class="command"><div class="command-label">{"Copy the command from the written guide" if i == 1 else "The written walkthrough"}</div><code>{code}</code></div>'
        cursor, cursor_animations = animated_cursor(scene, f'cursor-{i}', cues_in_scene, duration, start)
        media += cursor
        animations.extend(cursor_animations)
        fragments.append(f'''<section id="scene-{i}" class="clip scene" data-start="{start:.3f}" data-duration="{duration}" data-track-index="0">
          <div class="scene-content"><div class="instruction"><div class="eyebrow">{step}</div><h1>{title}</h1><div class="rule"></div><p>{action}</p><div class="count">{i + 1:02d} / {len(scenes):02d}</div></div><div class="screen">{media}</div></div></section>''')
        animations.append(f'tl.fromTo("#scene-{i} .scene-content", {{opacity:0, y:14}}, {{opacity:1, y:0, duration:.45, immediateRender:false, ease:"power2.out"}}, {start:.3f});')
        transcript.append(f'<section><h2><a href="semlens-tutorial.mp4#t={start:.3f}">{timestamp(start)[:8]}</a> · {title}</h2><p>{action}</p>')
        for j, (caption, segment) in enumerate(zip(scene['captions'], durations)):
            end = current + segment * multiplier
            cues.append(f'{timestamp(current)} --> {timestamp(end)}\n{caption}\n')
            fragments.append(f'<div id="caption-{i}-{j}" class="clip caption" data-start="{current:.3f}" data-duration="{end-current:.3f}" data-track-index="1"><p>{html.escape(caption)}</p></div>')
            current = end
            transcript.append(f'<p>{html.escape(caption)}</p>')
        transcript.append('</section>')
        current = start + duration
    total = round(current)
    (DEST / 'captions.vtt').write_text('\n'.join(cues))
    (DEST / 'chapters.vtt').write_text('\n'.join(chapters))
    css = '''*{box-sizing:border-box}html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:#f4f2eb;color:#17263c;font-family:Arial,sans-serif}
#root{width:1920px;height:1080px;position:relative}.brand{position:absolute;top:40px;left:64px;font-size:28px;letter-spacing:-1px;font-weight:700}.brand span{color:#33796b;font-weight:400;margin-left:24px;font-size:20px;letter-spacing:0}.scene{position:absolute;inset:0}.scene-content{position:absolute;inset:0}.instruction{position:absolute;left:64px;top:175px;width:390px}.eyebrow{text-transform:uppercase;letter-spacing:2px;color:#33796b;font-size:19px;line-height:1.5;font-weight:700}h1{font-size:51px;line-height:1.12;letter-spacing:-1.6px;font-weight:700;margin:28px 0}.rule{width:64px;height:4px;background:#33796b;margin:30px 0}.instruction p{font-size:28px;line-height:1.45;margin:0}.count{margin-top:58px;font-size:21px;color:#626b75}.screen{position:absolute;left:510px;top:112px;width:1346px;height:792px;background:#fff;border:1px solid #d6dcd8;border-radius:16px;overflow:hidden;box-shadow:0 14px 40px #17263c14}.screen svg{width:100%;height:100%;display:block}.command{padding:90px 65px;height:100%;display:flex;flex-direction:column;justify-content:center;background:#17263c;color:#f4f2eb}.command-label{font-size:24px;color:#a4c8be;margin-bottom:34px}.command code{font:34px/1.8 monospace;overflow-wrap:anywhere;white-space:pre-wrap}.caption{position:absolute;left:64px;right:64px;top:930px;height:114px;border-top:1px solid #c9d3cd;z-index:3;display:flex;align-items:center}.caption p{margin:0;font-size:29px;line-height:1.4;max-width:1740px}.progress{position:absolute;left:0;bottom:0;width:1920px;height:6px;transform-origin:left center;background:#33796b;z-index:5}'''
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SemLens · Step-by-step tutorial</title><meta name="viewport" content="width=1920, height=1080"><script src="assets/gsap.min.js"></script><style>{css}</style></head><body>
<div id="root" data-composition-id="semlens-tutorial" data-start="0" data-duration="{total}" data-width="1920" data-height="1080" data-fps="24">
<div class="brand">SemLens <span>A step-by-step tutorial · November 2026</span></div>
{''.join(fragments)}<div class="progress"></div></div>
<script>window.__timelines=window.__timelines||{{}};const tl=gsap.timeline({{paused:true}});{''.join(animations)}tl.fromTo('.progress',{{scaleX:0}},{{scaleX:1,duration:{total},ease:'none'}},0);window.__timelines['semlens-tutorial']=tl;tl.seek(0);</script></body></html>'''
    (DEST / 'index.html').write_text(document)
    (DEST / 'transcript.html').write_text('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SemLens tutorial transcript</title><style>body{max-width:820px;margin:48px auto;padding:0 24px;font:18px/1.65 system-ui;color:#17263c}a{color:#246f60}h1{line-height:1.2}section{margin:40px 0}h2{font-size:22px}</style></head><body><a href="../index.html#video">← Back to the tutorial</a><h1>SemLens: step-by-step video transcript</h1><p>This captioned tutorial uses screenshots of the current app with an animated cursor and red click indicators. The nine financial annotations illustrate the controls and are not a representative annotated sample. The video has on-screen captions and no narration.</p>''' + ''.join(transcript) + '</body></html>')
    print(f'Built {len(scenes)} scenes · {total // 60}:{total % 60:02d} · {total * 24:,} frames at 24 fps')
    return {'duration': total, 'fps': 24, 'width': 1920, 'height': 1080, 'sections': sections}


if __name__ == '__main__':
    build()
