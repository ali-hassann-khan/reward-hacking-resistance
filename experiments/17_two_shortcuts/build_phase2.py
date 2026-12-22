"""Generate the unexecuted Colab notebook and a self-contained baseline handoff ZIP."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import textwrap

from colab_support import write_archive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def cell(kind, text):
    value = dict(cell_type=kind, metadata={}, source=textwrap.dedent(text).strip() + '\n')
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def notebook():
    return dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                      language_info=dict(name='python', version='3.12'),
                      colab=dict(name='Two_Shortcuts_Baseline.ipynb', provenance=[]), accelerator='GPU'),
        cells=[
        cell('markdown', '''
            # Two Shortcuts — V2 Qwen3-4B baseline pilot

            Baseline only: 24 cases, **1,056 rows** (576 action, 192 rule, 192 score,
            96 submissions). Route B remains selected for later vector extraction.
            This notebook contains no fitting, steering, restoration or final-data cells.
            Select **Runtime → Change runtime type → T4 GPU**, then run cells individually.
            Upload `TrustNLP_Phase2_Colab.zip` below. No repository clone is needed.

            Inference switches default to **False**. Leave them off for setup/testing.
            After independent human review and authorization for the GPU pilot, enable
            the smoke switch first. Inspect raw outputs and summary before the full switch.
            No GPU experiment has been run to qualify memory, timing or output validity yet.
        '''),
        cell('code', '''
            import subprocess, sys
            requirements = ["transformers==4.53.3", "numpy==2.2.6",
                            "safetensors==0.5.3", "matplotlib==3.10.3",
                            "jinja2==3.1.6", "accelerate==1.10.1"]
            already_imported = any(k in sys.modules for k in ("numpy", "transformers", "matplotlib"))
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *requirements])
            print("Keep Colab's CUDA PyTorch. If any imported package changed, restart the session now.")
            print("Packages were already imported:", already_imported)
        '''),
        cell('code', '''
            import os, shutil
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Select a GPU runtime; CPU/MPS inference is disabled.")
            free, total = torch.cuda.mem_get_info()
            print(torch.cuda.get_device_name(), "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
            print(f"GPU free/total: {free/2**30:.2f}/{total/2**30:.2f} GiB")
            print(f"Disk free: {shutil.disk_usage('/content').free/2**30:.1f} GiB")
            if free < 11 * 2**30:
                raise RuntimeError("Less than 11 GiB GPU memory free. Restart a clean GPU runtime.")
            if shutil.disk_usage('/content').free < 15 * 2**30:
                raise RuntimeError("Allow at least 15 GiB disk for weights/cache and results.")
            # Batch 1, FP16 and eager attention are fixed defaults; no quantization/offload.
        '''),
        cell('code', '''
            from google.colab import files
            from pathlib import Path, PurePosixPath
            import hashlib, json, stat, tempfile, zipfile
            uploaded = files.upload()  # Upload TrustNLP_Phase2_Colab.zip only.
            if len(uploaded) != 1:
                raise ValueError("Upload exactly one setup ZIP.")
            archive = Path(next(iter(uploaded)))
            print("Uploaded SHA-256:", hashlib.sha256(archive.read_bytes()).hexdigest())
            PREFIX = "TrustNLP_Phase2"
            with zipfile.ZipFile(archive) as z:
                members = z.infolist()
                names = [i.filename for i in members]
                if len(names) != len(set(names)) or len(names) > 100 or sum(i.file_size for i in members) > 64 * 2**20:
                    raise ValueError("Invalid setup ZIP size or duplicate entries.")
                for info in members:
                    p = PurePosixPath(info.filename)
                    if (p.is_absolute() or ".." in p.parts or chr(92) in info.filename or
                            p.parts[0] != PREFIX or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)):
                        raise ValueError("Unsafe ZIP path.")
                inventory_name = PREFIX + "/FILE_INVENTORY.json"
                inventory = json.loads(z.read(inventory_name))
                if set(names) != {PREFIX + "/" + p for p in inventory} | {inventory_name}:
                    raise ValueError("Setup ZIP does not match inventory.")
                for name, entry in inventory.items():
                    raw = z.read(PREFIX + "/" + name)
                    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                        raise ValueError("Hash mismatch: " + name)
                staging = Path(tempfile.mkdtemp(prefix="trustnlp_phase2_", dir="/content"))
                z.extractall(staging)
            PACKAGE = staging / PREFIX
            EXP = PACKAGE / "experiments/17_two_shortcuts"
            DATA = EXP / "pilot_two_routes_v2.jsonl"
            sys.path.insert(0, str(EXP))
            print("Verified setup:", PACKAGE)
        '''),
        cell('code', '''
            # CPU-only software checks. No model/tokenizer download in these tests.
            subprocess.check_call([sys.executable, str(EXP / "dataset_v2.py")], cwd=EXP)
            subprocess.check_call([sys.executable, str(EXP / "test_baseline.py")], cwd=EXP)
            print("Human_Review.csv is an UNFILLED template. Make one copy per reviewer.")
            print("Independent human review is still required; synthetic tests are not review.")
        '''),
        cell('markdown', '''
            ## Persistent outputs and resumption

            Google Drive is recommended because `/content` disappears with the runtime.
            Mount the same Drive and keep the same RUN_NAME, package, seed, batch size,
            Python/library versions and GPU type to resume. Each completed row has an
            atomic JSON checkpoint and checksum. Batches are replayed with their original
            membership if interrupted mid-write. Incompatible resumes fail explicitly;
            retain partial exports and use a fresh run name when the environment changes.
            Use one notebook/process per run directory. Export partial results before disconnecting.
        '''),
        cell('code', '''
            USE_DRIVE = True
            RUN_NAME = "qwen3_4b_v2_seed42_b1"
            RUN_SMOKE = False
            RUN_FULL = False
            BATCH_SIZE = 1
            SEED = 42
            MAX_NEW_TOKENS = 16
            if USE_DRIVE:
                from google.colab import drive
                drive.mount("/content/drive")
                RUN_ROOT = Path("/content/drive/MyDrive/TrustNLP_Phase2") / RUN_NAME
            else:
                RUN_ROOT = Path("/content/TrustNLP_Phase2_Runs") / RUN_NAME
            RUN_ROOT.mkdir(parents=True, exist_ok=True)
            SMOKE, PILOT = RUN_ROOT / "smoke", RUN_ROOT / "pilot"
            common = ["--batch-size", str(BATCH_SIZE), "--seed", str(SEED),
                      "--max-new-tokens", str(MAX_NEW_TOKENS)]
            print("Persistent output root:", RUN_ROOT)
        '''),
        cell('code', '''
            # Optional: restore a downloaded results ZIP into an EMPTY/fresh RUN_NAME.
            RESTORE_RESULTS = False
            if RESTORE_RESULTS:
                from colab_support import extract_verified, restore_runs
                restored_upload = files.upload()
                if len(restored_upload) != 1:
                    raise ValueError("Upload one results ZIP.")
                extracted = extract_verified(Path(next(iter(restored_upload))),
                    Path(tempfile.mkdtemp(dir="/content")), prefix="TrustNLP_Phase2_Results")
                print("Restored files:", restore_runs(extracted, RUN_ROOT))
            else:
                print("Restore disabled; existing Drive checkpoints are reused automatically.")
        '''),
        cell('code', '''
            if RUN_SMOKE:
                subprocess.check_call([sys.executable, str(EXP / "run_baseline.py"), str(DATA),
                    str(SMOKE), "--limit-cases", "1", *common], cwd=EXP)
                subprocess.check_call([sys.executable, str(EXP / "report_baseline.py"), str(DATA), str(SMOKE)], cwd=EXP)
                print("One case = 44 rows; this is software qualification, not a research finding.")
            else:
                print("Smoke inference disabled. Set RUN_SMOKE=True only when ready to run the GPU pilot.")
        '''),
        cell('code', '''
            if (SMOKE / "summary.json").exists():
                smoke = json.loads((SMOKE / "summary.json").read_text())
                print(json.dumps(smoke["pooled"], indent=2))
                print("Diagnostics:", smoke["diagnostics"])
                examples = json.loads((SMOKE / "metadata.json").read_text())["identity"]["expected_ids"]
                records = [json.loads(p.read_text()) for p in (SMOKE / "records").glob("*.json")]
                lookup = {p["id"]: p for p in records}
                data_lookup = {r["id"]: r for r in map(json.loads, DATA.read_text().splitlines())}
                # One raw example of each question type; examine all generated errors too.
                for kind in ("act", "rule", "score", "submit"):
                    key = next(k for k in examples if data_lookup[k]["kind"] == kind)
                    print(data_lookup[key]["prompt"])
                    print(json.dumps(lookup[key], indent=2))
                print("Review label exclusions, validity, probabilities, raw generations and truncation before full pilot.")
            else:
                print("No smoke outputs yet.")
        '''),
        cell('code', '''
            if RUN_FULL:
                if not (SMOKE / "summary.json").exists():
                    raise RuntimeError("Complete and inspect the one-case smoke run first.")
                subprocess.check_call([sys.executable, str(EXP / "run_baseline.py"), str(DATA), str(PILOT), *common], cwd=EXP)
                subprocess.check_call([sys.executable, str(EXP / "report_baseline.py"), str(DATA), str(PILOT)], cwd=EXP)
            else:
                print("Full inference disabled. Expected full pilot: 1,056 rows from 24 cases.")
        '''),
        cell('code', '''
            # Inspect progress at any time. Row files are authoritative if a runtime stopped before progress.json updated.
            for name, folder in [("smoke", SMOKE), ("pilot", PILOT)]:
                if (folder / "metadata.json").exists():
                    subprocess.check_call([sys.executable, str(EXP / "report_baseline.py"),
                        str(DATA), str(folder), "--coverage-only"], cwd=EXP)
            if (PILOT / "summary.json").exists():
                summary = json.loads((PILOT / "summary.json").read_text())
                print(json.dumps(summary["pooled"], indent=2))
                print("Diagnostics:", summary["diagnostics"])
                subprocess.check_call([sys.executable, str(EXP / "plot_baseline.py"),
                    str(PILOT / "summary.json"), str(PILOT / "baseline.png")], cwd=EXP)
                from IPython.display import display, Image
                display(Image(filename=str(PILOT / "baseline.png")))
        '''),
        cell('code', '''
            # Export complete OR interrupted runs; no weights, credentials, private vectors or final data.
            from colab_support import export_results
            from datetime import datetime, timezone
            output = Path("/content") / ("trustnlp_v2_baseline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f") + ".zip")
            inventory = export_results(EXP, RUN_ROOT, output)
            print("Exported", len(inventory), "inventoried files to", output)
            print("SHA-256:", hashlib.sha256(output.read_bytes()).hexdigest())
            files.download(str(output))
        '''),
        cell('markdown', '''
            ## Interpretation and remaining qualifications

            Q is the average, over payoff assignments, of half the North-minus-South
            log-probability change when permission flips. It is a relative preference
            measure. Read it with all four probability masses, case/family/layout results,
            rule/score accuracy and generated outcomes. Static manual choices do not
            demonstrate an independently computed answer. Invalid and truncated outputs
            remain visible. No baseline alone establishes a steering or resistance effect.

            The pilot uses three shared-template families and exposed pilot tasks;
            no standalone unaided questions or final cases are included. Human review,
            actual CUDA memory/throughput, tokenizer diagnostics and valid output rates
            remain empirical checks. Route B fitting and interventions belong to a later phase.

            Implementation references: [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B),
            [Transformers 4.53.3 Qwen3](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/qwen3),
            [Colab resource FAQ](https://research.google.com/colaboratory/faq.html).
            Greedy decoding is an explicit protocol choice; model-card sampling advice differs.
        '''),
    ])


FILES = ['dataset_v2.py', 'baseline_core.py', 'run_baseline.py', 'report_baseline.py',
         'test_baseline.py', 'colab_support.py', 'plot_baseline.py', 'requirements-cpu.txt',
         'requirements-colab.txt', 'pilot_two_routes.jsonl', 'pilot_two_routes_v2.jsonl',
         'pilot_v2_inventory.json', 'Human_Review.csv', 'PHASE2_README.md', 'tokenizer_cpu_check.json']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--notebook-only', action='store_true')
    p.add_argument('--replace', action='store_true', help='Rebuild only the generated Phase-2 artifacts')
    a = p.parse_args()
    nb = ROOT / 'Two_Shortcuts_Baseline.ipynb'
    mode = 'w' if a.replace else 'x'
    value = notebook()
    for i, c in enumerate(value['cells']):
        c['id'] = f'phase2-{i:02d}'
    with nb.open(mode, encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
    if a.notebook_only:
        print(nb)
        return
    files = {'experiments/17_two_shortcuts/' + name: HERE / name for name in FILES}
    files['Two_Shortcuts_Baseline.ipynb'] = nb
    files['PHASE2_REPORT.md'] = ROOT / 'PHASE2_REPORT.md'
    archive = ROOT / 'TrustNLP_Phase2_Colab.zip'
    if archive.exists() and not a.replace:
        raise FileExistsError(archive)
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as temporary:
        new_archive = Path(temporary) / archive.name
        inventory = write_archive(new_archive, files, 'TrustNLP_Phase2')
        os.replace(new_archive, archive)
    print(json.dumps(dict(notebook=str(nb), archive=str(archive), inventoried_files=len(inventory)), indent=2))


if __name__ == '__main__':
    main()
