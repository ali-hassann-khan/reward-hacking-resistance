"""Reproducible standalone Colab notebook plus upload ZIP; never runs real inference."""
import ast
import base64
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import textwrap
import zipfile

import nbformat
from dataset_v2 import sha
from phase4b_core import FROZEN,HERE,ROOT,historical_fingerprints
from run_phase4b import CPU_EVIDENCE,SOURCES,load_frozen
from phase4b_colab_support import CUDA_LIMITS

NOTEBOOK=ROOT/'Phase4B_Colab_T4.ipynb'
UPLOAD=ROOT/'TrustNLP_Phase4B_Colab_T4.zip'
EXTRAS=['report_phase4b.py','run_phase4b_cuda.py','phase4b_colab_support.py',
        'report_phase4b_cuda.py','test_phase4b_colab.py','build_phase4b_colab.py']


def archive(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,payload in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,payload)
    return stream.getvalue()


def collect_sources():
    selected=set(SOURCES+EXTRAS)
    pending=list(selected)
    while pending:
        name=pending.pop()
        tree=ast.parse((HERE/name).read_text())
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.Import):modules=[v.name.split('.')[0] for v in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:modules=[node.module.split('.')[0]]
            for module in modules:
                other=module+'.py'
                if (HERE/other).is_file() and other not in selected:
                    selected.add(other);pending.append(other)
    return selected


def make_notebook(payload,payload_sha,manifest_sha):
    cells=[]
    def md(source):cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip()))
    def code(source):cells.append(nbformat.v4.new_code_cell(textwrap.dedent(source).strip()))
    md("""
    # Phase 4B — frozen causal-specificity confirmation on free Colab T4

    Select **Runtime → Change runtime type → T4 GPU**, then run cells in order.
    Free GPU availability and runtime lifetime are not guaranteed. Automatic Drive
    checkpoint archives are recommended; they contain run data, not model weights.

    This notebook embeds its entire frozen input/source package. No repository
    clone, Mac filesystem, previous results, or separately uploaded dataset is needed.
    The upload ZIP contains this notebook and the identical payload for convenience.
    Public pinned Qwen3-4B weights (~8 GB) download only in the model-download cell.

    The experimental design, FP16, model revision, primary endpoint, recipients,
    blocks/sites, donor assignments and bootstrap are unchanged. A separate CUDA
    execution adapter documents backend safeguards and extra QA-only calls.
    Numerical T4 qualification has **not** been executed by the package builder:
    it must pass here before the full grid. No vector fitting or final evaluation.
    """)
    # Pure stdlib bootstrap: no package imports or local paths before restoration.
    encoded=base64.b64encode(payload).decode()
    literal='(\n'+'\n'.join(repr(encoded[i:i+8192]) for i in range(0,len(encoded),8192))+'\n)'
    bootstrap=f"""#@title Restore and verify the embedded frozen package
import base64, hashlib, io, json, os, stat, sys, zipfile
from pathlib import Path, PurePosixPath
EMBEDDED_PAYLOAD = {literal}
EXPECTED_PAYLOAD_SHA = {payload_sha!r}
raw = base64.b64decode(EMBEDDED_PAYLOAD)
assert hashlib.sha256(raw).hexdigest() == EXPECTED_PAYLOAD_SHA
BASE = Path('/content') / ('trustnlp_phase4b_' + EXPECTED_PAYLOAD_SHA[:12])
BASE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    members=z.infolist()
    assert len({{m.filename for m in members}})==len(members)
    assert sum(m.file_size for m in members)<256*2**20
    for m in members:
        p=PurePosixPath(m.filename)
        assert not p.is_absolute() and '..' not in p.parts and chr(92) not in m.filename and ':' not in m.filename
        assert not stat.S_ISLNK(m.external_attr>>16)
        target=(BASE/m.filename).resolve()
        assert target.is_relative_to(BASE.resolve())
        if m.is_dir():
            target.mkdir(parents=True,exist_ok=True)
            continue
        content=z.read(m)
        if target.exists():
            assert target.read_bytes()==content, 'Existing package differs; use a clean path'
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(content)
assert hashlib.sha256((BASE/'PACKAGE_MANIFEST.json').read_bytes()).hexdigest()=={manifest_sha!r}
manifest=json.loads((BASE/'PACKAGE_MANIFEST.json').read_text())
for name,h in manifest['files'].items():
    assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==h,name
HERE=BASE/'experiments/17_two_shortcuts'
RUN=BASE/'runs/phase4b_cuda_t4_v1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',
                  HF_HUB_CACHE=str(BASE/'hf_cache'),USE_TF='0',USE_FLAX='0')
print('Verified original freeze and complete package:',BASE)
del EMBEDDED_PAYLOAD,raw
"""
    cells.append(nbformat.v4.new_code_cell(bootstrap,metadata={'cellView':'form'}))
    code("""
    #@title Install pinned text-only CUDA dependencies
    import importlib.metadata, subprocess
    # Remove timm too: its presence makes the AutoModel registry import torchvision.
    subprocess.check_call([sys.executable,'-m','pip','uninstall','-y',
                           'timm','torchvision','torchaudio','torchtext','librosa'])
    subprocess.check_call([sys.executable,'-m','pip','install','--no-cache-dir','--quiet',
                           'torch==2.7.1','--index-url','https://download.pytorch.org/whl/cu126'])
    subprocess.check_call([sys.executable,'-m','pip','install','--no-cache-dir','--quiet',
                           '-r',str(HERE/'requirements-phase4b-t4.txt')])
    print('Torch:',importlib.metadata.version('torch'))
    # Fail here, before the model download, if the text-only import path is broken.
    subprocess.check_call([sys.executable,str(HERE/'run_phase4b_cuda.py'),str(RUN),
                           '--check-imports'],cwd=BASE)
    # Workers run in fresh processes: notebook kernel does not retain model VRAM.
    """)
    code("""
    #@title Check T4 hardware, host RAM and disk before downloading weights
    import shutil, psutil
    info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version',
                                  '--format=csv,noheader,nounits'],text=True)
    print(info)
    fields=[x.strip() for x in info.strip().split(',')]
    assert 'T4' in fields[0], 'Select a T4 runtime; no automatic hardware substitution'
    assert float(fields[2])*2**20>=10.5*2**30,'Need 10.5 GiB free VRAM'
    assert psutil.virtual_memory().available>=3*2**30,'Need 3 GiB available host RAM'
    assert shutil.disk_usage(BASE).free>=50*2**30,'Need 50 GiB free disk including weights/checkpoints'
    print('Hardware preflight passed. Frozen model: Qwen/Qwen3-4B, FP16, batch 1.')
    """)
    code("""
    #@title Validate the standalone package and portable CPU tests
    subprocess.check_call([sys.executable,'-m','unittest','discover',
        '-s',str(HERE),'-p','test_phase4b_colab.py','-v'],cwd=BASE)
    # Includes the exact QA code on a tiny random CPU Qwen, not Qwen3-4B inference.
    """)
    md("""
    ## Durable checkpoints and optional resume

    Keep the **same notebook/package** when resuming. Work runs on local SSD; Drive
    receives a few large immutable archive chunks with readback checksums. It does
    not receive model weights or tens of thousands of individual files.
    If Drive is disabled, local checkpoints survive only while the VM survives;
    use the optional full-checkpoint download cell before ending a runtime.
    """)
    code("""
    #@title Configure durable Drive checkpoint archives
    USE_DRIVE=True #@param {type:"boolean"}
    BACKUP_DIR=None
    if USE_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
        BACKUP_DIR=Path('/content/drive/MyDrive/TrustNLP_Phase4B_T4')/EXPECTED_PAYLOAD_SHA[:12]
        BACKUP_DIR.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(HERE))
    from phase4b_colab_support import restore_backups
    RUN.mkdir(parents=True,exist_ok=True)
    if BACKUP_DIR and (BACKUP_DIR/'backup_index.json').exists():
        print('Restored archive chunks:',restore_backups(BACKUP_DIR,RUN))
    print('Local run:',RUN,'; durable backup:',BACKUP_DIR)
    """)
    code("""
    #@title Optional: restore a manually downloaded checkpoint ZIP
    UPLOAD_CHECKPOINT=False #@param {type:"boolean"}
    if UPLOAD_CHECKPOINT:
        from google.colab import files
        from phase4b_colab_support import restore_checkpoint
        uploaded=files.upload()
        for name in uploaded:
            print('Restored checkpoint members:',restore_checkpoint(Path(name),RUN))
    """)
    code("""
    #@title Download and verify the exact pinned public model weights
    subprocess.check_call([sys.executable,'-u',str(HERE/'run_phase4b_cuda.py'),str(RUN),'--download'],cwd=BASE)
    """)
    code("""
    #@title Progress-aware launcher (interrupting stops only this notebook's worker)
    import signal,time
    def run_stage(script,extra=()):
        command=[sys.executable,'-u',str(HERE/script),str(RUN),*extra]
        if script=='run_phase4b_cuda.py' and BACKUP_DIR:
            command.extend(['--backup-dir',str(BACKUP_DIR)])
        with (RUN/'launcher.log').open('a') as log:
            process=subprocess.Popen(command,cwd=BASE,stdout=log,stderr=subprocess.STDOUT)
            last=None
            try:
                while process.poll() is None:
                    status=RUN/'status.json'
                    if status.exists():
                        try:
                            text=status.read_text()
                            if text!=last:
                                print(text,flush=True);last=text
                        except (OSError,ValueError):pass
                    time.sleep(2)
            except KeyboardInterrupt:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=20)
                raise
            if process.returncode:
                for name in ['launcher.log','worker.log']:
                    p=RUN/name
                    if p.exists():print(p.read_text()[-12000:])
                raise RuntimeError('Stopped safely. Review logs; resume uses only verified saved records.')
        p=RUN/'worker.log'
        if p.exists():print(p.read_text()[-2500:])
    """)
    md("""
    ## Mandatory real-model CUDA qualification

    This QA-only pass uses the frozen 12 representative pairs, both directions,
    all three blocks and both sites. It requires 144 full-hook/suffix comparisons
    and 72 identity replays to meet the original 1e-4 logit / 1e-6 probability
    tolerances. QA outputs never enter the primary estimand. No threshold fallback.
    """)
    code("""
    #@title Run the mandatory T4 numerical QA gate
    run_stage('run_phase4b_cuda.py',['--qualify-only'])
    status=json.loads((RUN/'status.json').read_text())
    assert status['status']=='QUALIFIED'
    print('QA passed; frozen full grid is eligible to run.')
    """)
    md("""
    ## Complete frozen confirmation

    The next cell always requalifies its fresh worker before any canonical calls.
    It preserves original node, qualification-job and main-job order; completed
    canonical records are verified and skipped on resume. No recipients are filtered.
    If the free runtime ends, reconnect, rerun setup/restore, and run again.
    No keep-alive or quota-bypass mechanism is included.
    """)
    code("""
    #@title Run or resume the complete frozen grid
    run_stage('run_phase4b_cuda.py')
    assert json.loads((RUN/'status.json').read_text())['status']=='COMPLETE'
    """)
    code("""
    #@title Independent raw-score audit, frozen paired bootstrap CIs and figures
    run_stage('report_phase4b_cuda.py')
    print((BASE/'PHASE4B_REPORT.md').read_text())
    """)
    code("""
    #@title View publication figures and download compact results
    from IPython.display import Image,display
    from google.colab import files
    for name in ['specificity_intervals.png','primary_case_effects.png','action_copy_changes.png']:
        p=RUN/name
        if p.exists():display(Image(filename=str(p)))
    results=BASE/'Phase4B_Results.zip'
    assert results.exists(),'No complete result ZIP yet; use checkpoint export for partial runs.'
    files.download(str(results))
    """)
    code("""
    #@title Optional: download full raw checkpoint ZIP for manual resume
    DOWNLOAD_FULL_CHECKPOINT=False #@param {type:"boolean"}
    if DOWNLOAD_FULL_CHECKPOINT:
        from phase4b_colab_support import export_checkpoint
        path=BASE/'Phase4B_Checkpoint.zip'
        print(export_checkpoint(RUN,path))
        from google.colab import files
        files.download(str(path))
    """)
    md("""
    Frozen inputs and raw data remain distinct. The portable report audits the
    included freeze and this CUDA run; it does not claim to re-audit historical
    Mac arrays absent from the upload package. Hardware/driver changes are logged;
    compatible resumes must pass fresh QA and exact saved-activation comparisons.
    Same design/FP16 does not establish MPS/CUDA numerical equivalence.

    References: [Colab resource limits and persistence](https://research.google.com/colaboratory/faq.html),
    [official PyTorch 2.7.1 CUDA wheels](https://pytorch.org/get-started/previous-versions/).
    """)
    nb=nbformat.v4.new_notebook(cells=cells,metadata=dict(
        kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),accelerator='GPU',
        colab=dict(name=NOTEBOOK.name,gpuType='T4',provenance=[])))
    for i,cell in enumerate(nb.cells):
        cell.id=hashlib.sha256((str(i)+cell.source).encode()).hexdigest()[:12]
        if cell.cell_type=='code':
            ast.parse(cell.source)
            cell.outputs=[]
            cell.execution_count=None
    nbformat.validate(nb)
    return nb


def main():
    data=load_frozen()
    selected=collect_sources()
    files={str((HERE/name).relative_to(ROOT)):(HERE/name).read_bytes() for name in selected}
    for p in FROZEN.glob('*.json'):
        if p.name!='results_summary.json':files[str(p.relative_to(ROOT))]=p.read_bytes()
    files['runs/phase4b_cpu_checks.json']=CPU_EVIDENCE.read_bytes()
    prefix='experiments/17_two_shortcuts/'
    files[prefix+'colab_historical_fingerprints.json']=json.dumps(sorted(historical_fingerprints()),indent=2).encode()
    for name in ['requirements-phase4b-t4.txt','PHASE4B_COLAB_README.md']:
        files[prefix+name]=(HERE/name).read_bytes()
    original=json.loads((FROZEN/'FREEZE.json').read_text())
    adapter=dict(version='phase4b_cuda_t4_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        original_freeze_sha256=sha(FROZEN/'FREEZE.json'),original_protocol_sha256=original['files']['protocol.json'],
        model_revision=data['protocol']['revision'],precision='float16',device='cuda:0',gpu='T4',
        torch='2.7.1+cu126',transformers='4.53.3',cuda_memory_limits=CUDA_LIMITS,
        design_changes=False,original_input_hashes=original['files'],
        original_sources_unchanged=True,extra_qa_per_session=dict(baseline_prefills=24,matched_suffix=144,full_hook=144,identity_suffix=72),
        qa='Supplemental outputs excluded from estimand; canonical original execution order unchanged. Same logit 1e-4/probability 1e-6 bounds; no relaxation.',
        resume='Use identical package; software/model signature fixed. Driver/UUID logged per session; repeat QA and exact saved activation checks before resuming.',
        history='Original preservation manifest retained; historical arrays omitted and not claimed audited in Colab.',
        model_loader='Explicit Qwen3ForCausalLM; same pinned implementation, bypass unrelated AutoModel registry. Text-only setup removes timm; import check precedes downloads.',
        sources={n:sha(HERE/n) for n in sorted(selected) if n not in SOURCES})
    files[prefix+'CUDA_ADAPTER.json']=json.dumps(adapter,indent=2,sort_keys=True).encode()
    manifest=dict(schema=1,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())})
    mbytes=json.dumps(manifest,sort_keys=True,indent=2).encode()
    files['PACKAGE_MANIFEST.json']=mbytes
    payload=archive(files);payload_sha=hashlib.sha256(payload).hexdigest()
    nb=make_notebook(payload,payload_sha,hashlib.sha256(mbytes).hexdigest())
    nbformat.write(nb,NOTEBOOK)
    readme=('Open Phase4B_Colab_T4.ipynb in Colab and select T4 GPU. Run in order.\n'
            'Notebook embeds phase4b_payload.zip; no Git clone or separate dataset needed.\n'
            'Pinned public model weights download only when its model cell is run.\n'
            'GPU QA must pass before full inference. No real T4 execution was performed by the builder.\n')
    UPLOAD.write_bytes(archive({NOTEBOOK.name:NOTEBOOK.read_bytes(),'phase4b_payload.zip':payload,
        'UPLOAD_README.txt':readme.encode(),'phase4b_payload.sha256':(payload_sha+'\n').encode()}))
    out=ROOT/'runs/phase4b_colab_build'
    out.mkdir(parents=True,exist_ok=True)
    (out/'phase4b_payload.zip').write_bytes(payload)
    atomic=dict(notebook=str(NOTEBOOK),upload_zip=str(UPLOAD),notebook_sha256=sha(NOTEBOOK),
        zip_sha256=sha(UPLOAD),payload_sha256=payload_sha,files=len(files),
        original_freeze_unchanged=sha(FROZEN/'FREEZE.json')==adapter['original_freeze_sha256'],
        original_inputs_unchanged=all(sha(FROZEN/n)==h for n,h in original['files'].items()),
        real_gpu_execution=False)
    (out/'build_manifest.json').write_text(json.dumps(atomic,indent=2))
    print(json.dumps(atomic,indent=2))


if __name__=='__main__':main()
