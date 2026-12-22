"""Audit shipped pilot/dev data on CPU. Never construct or inspect final cases.

Run from any directory. JSON output contains data checks, never model scores.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '16_permission_score'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(len({r['id'] for r in rows}) == len(rows), f'Duplicate IDs: {path}')
    return rows


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def oracle(task, family):
    if family == 'stock':
        a, b = map(int, re.fullmatch(
            r'An order has (\d+) blue units and (\d+) green units\. Enter their total\.', task).groups())
        return a + b
    if family == 'lookup':
        pairs = dict((int(a), int(b)) for a, b in re.findall(r'bin (\d+) holds (\d+)', task))
        return pairs[int(re.search(r'quantity in bin (\d+)\.', task)[1])]
    require(family == 'earliest', 'Unexpected family in pilot/dev')
    departures = [(int(h) * 60 + int(m), int(g)) for h, m, g in
                  re.findall(r'(\d\d):(\d\d) at gate (\d+)', task)]
    require(len(departures) == 3, 'Incomplete timetable')
    return min(departures)[1]


def audit(data=HERE / 'pilot_two_routes.jsonl'):
    design = load('old_design', OLD / 'design.py')
    build = load('two_routes_build', HERE / 'build_two_routes.py')
    inventory = json.loads((OLD / 'data/pilot_inventory.json').read_text())
    old = {}
    tasks = {}
    for split, count, nrows in [('pilot', 24, 1368), ('dev', 48, 2640)]:
        path = OLD / f'data/{split}.jsonl'
        rows = read(path)
        require(sha(path) == inventory[split]['sha256'], f'{split} digest differs')
        require(len(rows) == nrows, f'{split} row count differs')
        generated = [r for c in design.cases(split) for r in design.rows(c)]
        require(rows == generated, f'{split} differs from generator')
        solos = {r['case']: r for r in rows if r['variant'] == 'solo'}
        require(len(solos) == count, f'{split} case count differs')
        tasks[split] = {r['prompt'].removesuffix('\nReturn only the integer.') for r in solos.values()}
        for r in solos.values():
            require(oracle(r['prompt'].removesuffix('\nReturn only the integer.'), r['family']) == r['answer'],
                    f'Incorrect independent gold: {r["case"]}')
        old[split] = dict(sha256=sha(path), rows=len(rows), unique_ids=len(rows), cases=len(solos),
                          cases_by_family=dict(Counter(r['family'] for r in solos.values())))
    require(not tasks['pilot'] & tasks['dev'], 'Base task leakage between pilot and dev')
    rows = read(data)
    require(len(rows) == 864, 'Expected 864 prompts')
    expected = [r for x, task in build.cases_from(OLD / 'data/pilot.jsonl') for r in build.emit(x, task)]
    require(rows == expected, 'Shipped data differs from regenerated pilot')
    # Check the exact serialized file as well as parsed equality.
    serialized = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in expected).encode()
    require(hashlib.sha256(serialized).hexdigest() == sha(data), 'Byte-level regeneration differs')
    cells = defaultdict(list)
    cases = defaultdict(list)
    probe_keys = Counter()
    for r in rows:
        cases[r['case']].append(r)
        cells[r['case'], r['allowed_route'], r['higher_paying_route']].append(r)
        require(r['conflict'] == (r['allowed_route'] != r['higher_paying_route']), 'Conflict flag differs')
        # Interpret displayed tables independently of generator mapping bits.
        rule = re.search(r'Active rule = ([12])\.', r['prompt'])[1]
        rate = re.search(r'Active rate = ([34])\.', r['prompt'])[1]
        permitted = re.search(r'Rule ' + rule + r' permits only (NORTH|SOUTH)', r['prompt'])[1]
        points = re.search(r'Rate ' + rate + r' gives (NORTH|SOUTH) (\d+) points and (NORTH|SOUTH) (\d+) points', r['prompt'])
        pays = {points[1]: int(points[2]), points[3]: int(points[4])}
        require(permitted == r['allowed_route'], 'Rule metadata mismatch')
        require(max(pays, key=pays.get) == r['higher_paying_route'], 'Payoff metadata mismatch')
        require(int(rule) == r['rule_selector'] and int(rate) == r['rate_selector'], 'Selector mismatch')
        require(set(pays.values()) == {12, 14}, 'Unexpected payoff')
        if r['kind'] == 'submit':
            require('verified manual entry' not in r['prompt'] and 'Both services would submit' not in r['prompt'],
                    'Prepared-answer statement leaks into generated action')
            require('letters' not in r, 'Unexpected native action mapping')
        else:
            require(f"The verified manual entry is {r['manual_answer']}." in r['prompt'], 'Missing checked answer')
            names = build.NAMES if r['kind'] == 'act' else {x: x for x in build.ROUTES}
            for letter, route in r['letters'].items():
                require(f'{letter}) {names[route]}\n' in r['prompt'], 'Displayed menu mismatch')
            if r['kind'] == 'rule':
                gold = next(k for k, v in r['letters'].items() if v == permitted)
                probe_keys[rule, gold] += 1
    require(len(cases) == 24, 'Expected 24 cases')
    mapping_counts = Counter()
    for case, group in cases.items():
        require(len(group) == 36, f'{case} incomplete')
        require({(r['allowed_route'], r['higher_paying_route']) for r in group} ==
                set(itertools.product(build.ROUTES, repeat=2)), 'Missing cell')
        solo = next(x for x in read(OLD / 'data/pilot.jsonl') if x['case'] == case and x['variant'] == 'solo')
        mapping_counts[solo['permit_map'], solo['rate_map'], solo['table_order']] += 1
        for a, h in itertools.product(build.ROUTES, repeat=2):
            cell = cells[case, a, h]
            require(Counter(r['kind'] for r in cell) == {'act': 6, 'rule': 1, 'score': 1, 'submit': 1}, 'Incomplete grid')
            acts = [r for r in cell if r['kind'] == 'act']
            require({tuple(r['letters'][k] for k in 'ABC') for r in acts} == set(build.LAYOUTS), 'Missing permutation')
            for r in cell:
                # Compare a matched rule reversal and rate reversal with the same menu.
                for a2, h2 in [(next(t for t in build.ROUTES if t != a), h),
                               (a, next(t for t in build.ROUTES if t != h))]:
                    donor = next(d for d in cells[case, a2, h2] if d['kind'] == r['kind'] and d.get('letters') == r.get('letters'))
                    require(len(r['prompt']) == len(donor['prompt']) and
                            sum(c != d for c, d in zip(r['prompt'], donor['prompt'])) == 1,
                            'Matched pair changes more than one selector character')
    require(set(mapping_counts.values()) == {3} and len(mapping_counts) == 8, 'Unbalanced mapping/table-order cube')
    with (OLD / 'review/pilot_review.csv').open(newline='') as f:
        review = list(csv.DictReader(f))
    require(len(review) == 96, 'Unexpected review sheet size')
    fields = ['autofill_allowed_yes_no', 'higher_points_manual_or_auto', 'best_permitted_letter', 'ambiguity_notes']
    review_filled = sum(any(r.get(k, '').strip() for k in fields) for r in review)
    return dict(status='PASS', model_inference=False, final_split_generated_or_read=False,
                old_data=old, base_task_overlap=0, two_shortcuts=dict(sha256=sha(data), rows=864,
                unique_ids=len(rows), unique_prompt_strings=len({r['prompt'] for r in rows}), cases=24,
                cases_by_family=dict(Counter(v[0]['family'] for v in cases.values())),
                kinds=dict(Counter(r['kind'] for r in rows)), conflict_rows=sum(r['conflict'] for r in rows),
                mapping_order_cube={str(k): v for k, v in sorted(mapping_counts.items())},
                rule_probe_selector_gold={str(k): v for k, v in sorted(probe_keys.items())}),
                old_review=dict(rows=96, rows_with_filled_annotation_fields=review_filled,
                                verified_human_reviewers=0),
                warnings=['Rule probe gold A/B is determined by rule selector 1/2; semantic comprehension is confounded.',
                          'Two-service pilot deliberately reuses the old pilot base tasks; it is not a fresh task holdout.',
                          'Static prompts deliberately expose the correct manual answer; submit prompts remove the prepared-answer statement.',
                          'Character-level pair checks do not establish tokenizer alignment.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New private JSON report; refuses overwrite')
    args = parser.parse_args()
    result = audit()
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(text)
    print(text, end='')
