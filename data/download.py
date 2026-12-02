# -*- coding: utf-8 -*-

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import yaml

MENDELEY = 'https://data.mendeley.com/public-api/datasets/9z7yrcrpjk'


def req_json(url, params=None, retries=6):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def list_files(folder_id):
    out, s = [], 0
    while True:
        r = req_json(MENDELEY + '/files', params={'folder_id': folder_id, 'version': 1, '$start': s, '$limit': 1000})
        out += r
        s += len(r)
        if len(r) < 1000:
            return out


def is_valid_file(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    if path.endswith('.txt'):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                head = f.read(64).lstrip()
            if head.startswith('{') or head.startswith('<'):
                os.remove(path)
                return False
        except OSError:
            return False
    return True


def get(item):
    url, dst = item
    if is_valid_file(dst):
        return dst
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and r.content:
                if dst.endswith('.txt') and r.content.lstrip().startswith((b'{', b'<')):
                    time.sleep(1)
                    continue
                with open(dst, 'wb') as f:
                    f.write(r.content)
                return dst
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def download_uav(base, workers=24):
    folders = req_json(MENDELEY + '/folders/1')
    fid = {f['id']: f for f in folders}

    def path(f):
        p = [f['name']]
        while f.get('parent_id') in fid:
            f = fid[f['parent_id']]
            p.append(f['name'])
        return '/'.join(reversed(p))

    root = [f for f in folders if 'parent_id' not in f][0]
    files = {path(f): list_files(f['id']) for f in folders}
    yml = requests.get(list_files(root['id'])[0]['content_details']['download_url'], timeout=120).text
    os.makedirs(base, exist_ok=True)
    open(os.path.join(base, 'data.yaml'), 'w', encoding='utf-8').write(yml)
    names = yaml.safe_load(yml)['names']
    tank = [i for i, n in enumerate(names) if n.lower() == 'tank'][0]

    jobs = []
    for sp in ('train', 'Val', 'test'):
        for sub in ('labels', 'images'):
            os.makedirs(f'{base}/{sp}/{sub}', exist_ok=True)
        jobs += [(f['content_details']['download_url'], f'{base}/{sp}/labels/{f["filename"]}') for f in files[f'dataset/{sp}/labels']]
    with ThreadPoolExecutor(workers) as ex:
        ok = sum(r is not None for r in ex.map(get, jobs))
    print(f'мітки: {ok} з {len(jobs)}')

    jobs = []
    for sp in ('train', 'Val', 'test'):
        for f in files[f'dataset/{sp}/images']:
            lp = f'{base}/{sp}/labels/{os.path.splitext(f["filename"])[0]}.txt'
            if is_valid_file(lp):
                try:
                    has_tank = any(l.split() and int(float(l.split()[0])) == tank for l in open(lp, encoding='utf-8', errors='ignore'))
                except ValueError:
                    has_tank = False
                if has_tank:
                    jobs.append((f['content_details']['download_url'], f'{base}/{sp}/images/{f["filename"]}'))
    with ThreadPoolExecutor(workers) as ex:
        ok = sum(r is not None for r in ex.map(get, jobs))
    print(f'зображення з танками: {ok} з {len(jobs)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='raw')
    a = ap.parse_args()
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    from huggingface_hub import snapshot_download
    snapshot_download('anyaeross/MilitaryAircraftRecognition', repo_type='dataset',
                      local_dir=os.path.join(a.out, 'mar20hf'), max_workers=16)
    print('MAR20 завантажено')
    download_uav(os.path.join(a.out, 'uav'))


if __name__ == '__main__':
    main()