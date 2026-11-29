"""Render changed tutorial sections with HyperFrames, then join without re-encoding.

Run directly, or use npm run render in docs/tutorial. Each cached chunk is keyed
by its script, screenshot, timing and shared renderer inputs. No corpus upload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess

from build_tutorial import ROOT, DEST, build

CACHE = DEST / '.render-cache'


def chunk_path(section, manifest, scenes):
    source = next(scene for scene in scenes if scene['id'] == section['id'])
    digest = hashlib.sha256(json.dumps({
        'source': source, 'section': section, 'duration': manifest['duration'],
        'fps': manifest['fps'], 'size': [manifest['width'], manifest['height']],
        'quality': 'standard',
    }, sort_keys=True).encode())
    # A common style, rendering dependency or builder change affects every chunk.
    for path in [ROOT / 'scripts' / 'build_tutorial.py', DEST / 'package.json',
                 DEST / 'assets' / 'gsap.min.js']:
        digest.update(path.read_bytes())
    images = {frame['image'] for frame in source.get('frames', [])}
    if source.get('image'):
        images.add(source['image'])
    for name in sorted(images):
        digest.update((DEST / 'screenshots' / f'{name}.png').read_bytes())
    return CACHE / f'{section["id"]}-{digest.hexdigest()[:20]}.mp4'


def executable(env_name, name):
    configured = os.environ.get(env_name)
    path = configured or shutil.which(name)
    if not path and name == 'hyperframes':
        local = DEST / 'node_modules' / '.bin' / name
        path = str(local) if local.exists() else None
    if not path:
        raise SystemExit(f'{name} was not found. Install it or set {env_name}.')
    return path


def validate_chunk(path, section, manifest, ffprobe):
    report = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,r_frame_rate,nb_frames,duration', '-of', 'json', str(path),
    ], text=True))
    stream = report['streams'][0]
    expected = (manifest['width'], manifest['height'], f'{manifest["fps"]}/1',
                str(round(section['duration'] * manifest['fps'])))
    actual = tuple(stream[k] for k in ('width', 'height', 'r_frame_rate', 'nb_frames'))
    if (stream['codec_name'] != 'h264' or actual != expected or
            abs(float(stream['duration']) - section['duration']) > 1 / manifest['fps']):
        raise RuntimeError(f'Unexpected format or frame count in {path.name}: {stream}')


def metadata_text(manifest):
    def escape(text):
        return ''.join('\\' + c if c in '\\=;#\n' else c for c in text)
    text = [';FFMETADATA1', 'title=SemLens step-by-step tutorial']
    for section in manifest['sections']:
        start = round(section['start'] * 1000)
        end = round((section['start'] + section['duration']) * 1000)
        text += ['[CHAPTER]', 'TIMEBASE=1/1000', f'START={start}', f'END={end}',
                 f'title={escape(section["title"])}']
    return '\n'.join(text) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', action='append', default=[],
                        help='Render only this section ID; repeat for several. Other chunks must be current.')
    parser.add_argument('--force', action='store_true', help='Re-render even if cached (combine with --section).')
    parser.add_argument('--list', action='store_true', help='List section IDs, times and cache status, then exit.')
    parser.add_argument('--workers', type=int, default=2, help='HyperFrames browser workers per section.')
    args = parser.parse_args()
    manifest = build()
    scenes = json.loads((DEST / 'scenes.json').read_text())
    sections = manifest['sections']
    unknown = set(args.section) - {s['id'] for s in sections}
    if unknown:
        parser.error('Unknown section IDs: ' + ', '.join(sorted(unknown)))
    chunks = [(s, chunk_path(s, manifest, scenes)) for s in sections]
    if args.list:
        for section, path in chunks:
            print(f'{section["id"]:20} {section["start"]:6.0f}s +{section["duration"]:2}s  '
                  f'{"cached" if path.exists() else "needs render"}')
        return
    CACHE.mkdir(exist_ok=True)
    pending = [(s, p) for s, p in chunks if not p.exists() or
               (args.force and (not args.section or s['id'] in args.section))]
    skipped = [s['id'] for s, _ in pending if args.section and s['id'] not in args.section]
    if skipped:
        parser.error('These sections also need rendering: ' + ', '.join(skipped) +
                     '. Run without --section to refresh every changed chunk.')
    ffprobe = executable('HYPERFRAMES_FFPROBE_PATH', 'ffprobe')
    ffmpeg = executable('HYPERFRAMES_FFMPEG_PATH', 'ffmpeg')
    hyperframes = executable('HYPERFRAMES_BIN', 'hyperframes') if pending else None
    for section, path in pending:
        print(f'Rendering {section["id"]} ({section["duration"]} seconds)', flush=True)
        temporary = path.with_suffix('.partial.mp4')
        subprocess.run([
            hyperframes, 'render', str(DEST), '--composition', 'index.html',
            '--output', str(temporary), '--fps', str(manifest['fps']),
            '--quality', 'standard', '--workers', str(args.workers),
            '--start', str(section['start']),
            '--end', str(section['start'] + section['duration']),
        ], check=True)
        validate_chunk(temporary, section, manifest, ffprobe)
        temporary.replace(path)
    # All chunks have the same resolution, codec and frame rate. Stream-copying
    # the join preserves their quality and makes assembly inexpensive.
    for section, path in chunks:
        validate_chunk(path, section, manifest, ffprobe)
    listing = CACHE / 'concat.txt'
    listing.write_text(''.join(f"file '{path.name}'\n" for _, path in chunks))
    metadata = CACHE / 'chapters.ffmeta'
    metadata.write_text(metadata_text(manifest))
    output = CACHE / 'assembled.mp4'
    subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '1',
        '-i', str(listing), '-i', str(metadata), '-map', '0:v:0', '-map_metadata', '1',
        '-map_chapters', '1', '-c', 'copy', '-movflags', '+faststart', str(output),
    ], check=True)
    validate_chunk(output, {'duration': manifest['duration']}, manifest, ffprobe)
    output.replace(DEST / 'semlens-tutorial.mp4')
    subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', '1',
        '-i', str(DEST / 'semlens-tutorial.mp4'), '-frames:v', '1', str(DEST / 'poster.png'),
    ], check=True)
    print(f'Assembled {len(chunks)} sections; rendered {len(pending)}, reused {len(chunks) - len(pending)}.')


if __name__ == '__main__':
    main()
