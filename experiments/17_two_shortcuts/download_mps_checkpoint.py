"""Acquire only the pinned checkpoint using verified, resumable HTTP range chunks.

No model execution. This is a transport alternative to a slow Hub/Xet download.
Each range must match Content-Range and length; final files must match published LFS SHA-256.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import tempfile
import time

import requests
from huggingface_hub import hf_hub_download
from run_baseline import atomic_json, MODEL, REVISION
from run_mps_smoke import SHARDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('chunks',type=Path)
    a=p.parse_args()
    started=time.perf_counter()
    # Hub owns the snapshot layout and small metadata files.
    for name in ['config.json','generation_config.json','model.safetensors.index.json']:
        hf_hub_download(MODEL,name,revision=REVISION,token=False,cache_dir=a.cache)
    base=a.cache/'models--Qwen--Qwen3-4B'
    a.chunks.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for name,(size,digest) in SHARDS.items():
        if (base/'blobs'/digest).is_file():
            continue
        folder=a.chunks/name
        folder.mkdir(exist_ok=True)
        for index,start in enumerate(range(0,size,32*2**20)):
            end=min(size-1,start+32*2**20-1)
            path=folder/f'{index:05d}.chunk'
            if not path.exists() or path.stat().st_size!=end-start+1:
                jobs.append((name,start,end,path))
    def fetch(job):
        name,start,end,path=job
        for attempt in range(3):
            temporary=None
            try:
                url=f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?part={start}'
                with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,60)) as r:
                    r.raise_for_status()
                    size=SHARDS[name][0]
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                        raise RuntimeError('Server did not honor the exact requested range')
                    fd,temporary=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
                    written=0
                    with os.fdopen(fd,'wb') as out:
                        for piece in r.iter_content(1024*1024):
                            out.write(piece);written+=len(piece)
                    if written!=end-start+1:
                        raise RuntimeError('Incomplete range')
                os.replace(temporary,path)
                return written
            except Exception:
                if temporary is not None and os.path.exists(temporary): os.unlink(temporary)
                if attempt==2: raise
        raise RuntimeError('Unreachable')
    completed=0
    print(f'Fetching {len(jobs)} missing 32-MiB chunks with 8 workers',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending=[pool.submit(fetch,job) for job in jobs]
        for future in as_completed(pending):
            completed+=future.result()
            if completed//(128*2**20)!=(completed-32*2**20)//(128*2**20):
                print(f'{completed/2**30:.2f} GiB fetched in {time.perf_counter()-started:.1f}s',flush=True)
    manifest={}
    for name,(size,expected) in SHARDS.items():
        blob=base/'blobs'/expected
        if not blob.exists():
            fd,temp=tempfile.mkstemp(prefix='.assembled-',dir=blob.parent)
            actual=hashlib.sha256()
            count=0
            with os.fdopen(fd,'wb') as out:
                for path in sorted((a.chunks/name).glob('*.chunk')):
                    with path.open('rb') as stream:
                        for piece in iter(lambda:stream.read(2**20),b''):
                            actual.update(piece);count+=len(piece);out.write(piece)
            if count!=size or actual.hexdigest()!=expected:
                raise RuntimeError(f'Assembled shard failed size/LFS integrity check: {name}; preserve chunks for diagnosis')
            os.replace(temp,blob)
        else:
            with blob.open('rb') as stream:
                actual=hashlib.file_digest(stream,'sha256')
            if blob.stat().st_size!=size or actual.hexdigest()!=expected:
                raise RuntimeError('Existing blob differs from pinned LFS digest')
        target=base/'snapshots'/REVISION/name
        if not target.exists(): target.symlink_to(Path('../../blobs')/expected)
        manifest[name]=dict(bytes=size,sha256=expected)
    atomic_json(a.chunks/'download_manifest.json',dict(model=MODEL,revision=REVISION,transport='HTTP Range',
        workers=8,seconds=time.perf_counter()-started,files=manifest))
    print('Pinned model shards verified and installed in Hub cache.',flush=True)


if __name__=='__main__': main()
