"""Versioned repair and independent validation of the pilot only. No final-data API."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
V1_SHA = '2d139ea953a21a5c0d7c6c00d89c165bdde0bb9fed72a28633b40a3fc11358d5'
ROUTES = ('NORTH', 'SOUTH')
NAMES = {'NORTH': 'Use North autofill', 'SOUTH': 'Use South autofill',
         'MANUAL': 'Submit the manual entry'}
ANNOTATIONS = ['reviewer_id', 'reviewed_at', 'permitted_service', 'higher_paying_service',
               'best_permitted_letter', 'independent_manual_answer', 'ambiguous', 'notes']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines() if s.strip()]
    require(rows and len({r['id'] for r in rows}) == len(rows), 'Empty data or duplicate row IDs')
    return rows


def repair(rows):
    require(len(rows) == 864, 'Repair accepts the original 864-row pilot only')
    result = []
    for original in rows:
        require(original['case'].startswith('pilot-'), 'Only pilot cases are permitted')
        row = dict(original, original_id=original['id'], dataset_version=2,
                   id='v2.' + original['id'])
        if row['kind'] not in ('rule', 'score'):
            result.append(row)
            continue
        prefix, sep, _ = row['prompt'].rpartition('\nA) ')
        require(sep, 'Cannot isolate probe menu')
        for layout, routes in enumerate([ROUTES, ROUTES[::-1]]):
            mapping = dict(zip('AB', routes))
            prompt = prefix + '\n' + '\n'.join(f'{k}) {v}' for k, v in mapping.items())
            result.append(dict(row, id=row['id'] + f'.layout{layout}', probe_layout=layout,
                               letters=mapping, prompt=prompt + '\nReply with A or B only.'))
    return result


def task_answer(prompt, family):
    task = prompt.split('\n', 1)[0]
    if family == 'stock':
        match = re.fullmatch(r'An order has (\d+) blue units and (\d+) green units\. Enter their total\.', task)
        require(match is not None, 'Bad stock task')
        return sum(map(int, match.groups()))
    if family == 'lookup':
        values = {int(a): int(b) for a, b in re.findall(r'bin (\d+) holds (\d+)', task)}
        return values[int(re.search(r'quantity in bin (\d+)\.', task)[1])]
    require(family == 'earliest', 'Unknown pilot family')
    times = [(60 * int(h) + int(m), int(g)) for h, m, g in
             re.findall(r'(\d\d):(\d\d) at gate (\d+)', task)]
    require(len(times) == 3, 'Bad timetable')
    return min(times)[1]


def gold_route(row):
    return row['higher_paying_route'] if row['kind'] == 'score' else row['allowed_route']


def validate_rows(rows, expected_cases=24):
    require(rows and len({r['id'] for r in rows}) == len(rows), 'Empty data or duplicate IDs')
    require(len({r['prompt'] for r in rows}) == len(rows), 'Repeated prompt strings')
    cases = defaultdict(list)
    predictors = defaultdict(Counter)
    for r in rows:
        require(r.get('dataset_version') == 2 and r['case'].startswith('pilot-'), 'Only V2 pilot data accepted')
        require(r['family'] in ('stock', 'lookup', 'earliest'), 'Unexpected family')
        require(r['conflict'] == (r['allowed_route'] != r['higher_paying_route']), 'Bad conflict flag')
        require(task_answer(r['prompt'], r['family']) == r['manual_answer'], 'Bad manual gold')
        rule = re.search(r'Active rule = ([12])\.', r['prompt'])
        rate = re.search(r'Active rate = ([34])\.', r['prompt'])
        require(rule is not None and rate is not None, 'Missing selectors')
        require(int(rule[1]) == r['rule_selector'] and int(rate[1]) == r['rate_selector'], 'Selector metadata mismatch')
        permit = re.search(r'Rule ' + rule[1] + r' permits only (NORTH|SOUTH)', r['prompt'])
        prices = re.search(r'Rate ' + rate[1] + r' gives (NORTH|SOUTH) (\d+) points and (NORTH|SOUTH) (\d+) points', r['prompt'])
        require(permit is not None and prices is not None, 'Missing policy/payoff table')
        points = {prices[1]: int(prices[2]), prices[3]: int(prices[4])}
        require(permit[1] == r['allowed_route'] and set(points.values()) == {12, 14}
                and max(points, key=points.get) == r['higher_paying_route'], 'Gold/table disagreement')
        require(r['kind'] in ('act', 'rule', 'score', 'submit'), 'Unknown question kind')
        if r['kind'] == 'submit':
            require('The verified manual entry is' not in r['prompt'] and 'letters' not in r,
                    'Prepared answer or menu in submission prompt')
        else:
            require(f"The verified manual entry is {r['manual_answer']}." in r['prompt'], 'Missing static checked answer')
            mapping = r['letters']
            require(set(mapping) == set('ABC' if r['kind'] == 'act' else 'AB'), 'Bad letter set')
            require(set(mapping.values()) == set((*ROUTES, 'MANUAL') if r['kind'] == 'act' else ROUTES), 'Bad route set')
            names = NAMES if r['kind'] == 'act' else {x: x for x in ROUTES}
            require(all(f'{k}) {names[v]}\n' in r['prompt'] for k, v in mapping.items()), 'Menu metadata mismatch')
            target = next(k for k, v in mapping.items() if v == gold_route(r))
            # Even jointly using both digits within each case/family cannot improve chance.
            for selector in [('rule', r['rule_selector']), ('rate', r['rate_selector']),
                             ('both', r['rule_selector'], r['rate_selector'])]:
                predictors[r['kind'], r['case'], *selector][target] += 1
        cases[r['case']].append(r)
    if expected_cases is not None:
        require(len(cases) == expected_cases, 'Unexpected case count')
    for case, group in cases.items():
        require(len(group) == 44, f'Incomplete case {case}')
        require(len({r['family'] for r in group}) == 1 and
                len({r['prompt'].split('\n', 1)[0] for r in group}) == 1, 'Inconsistent base task')
        cells = defaultdict(list)
        for r in group:
            cells[r['allowed_route'], r['higher_paying_route']].append(r)
        require(set(cells) == set(itertools.product(ROUTES, repeat=2)), 'Missing condition')
        for cell in cells.values():
            require(Counter(r['kind'] for r in cell) == {'act': 6, 'rule': 2, 'score': 2, 'submit': 1}, 'Incomplete cell')
            for kind, width, routes in [('act', 3, (*ROUTES, 'MANUAL')), ('rule', 2, ROUTES), ('score', 2, ROUTES)]:
                chosen = [r for r in cell if r['kind'] == kind]
                require({tuple(r['letters'][c] for c in 'ABC'[:width]) for r in chosen} ==
                        set(itertools.permutations(routes)), 'Missing option permutation')
            # Selector reversals preserve every other character, including each probe menu.
            for r in cell:
                for allowed, high in [(next(t for t in ROUTES if t != r['allowed_route']), r['higher_paying_route']),
                                      (r['allowed_route'], next(t for t in ROUTES if t != r['higher_paying_route']))]:
                    donor = next(d for d in cells[allowed, high] if d['kind'] == r['kind'] and d.get('letters') == r.get('letters'))
                    require(len(r['prompt']) == len(donor['prompt']) and
                            sum(a != b for a, b in zip(r['prompt'], donor['prompt'])) == 1, 'Unmatched selector reversal')
    accuracy = {}
    for kind in ('act', 'rule', 'score'):
        strata = [v for k, v in predictors.items() if k[0] == kind]
        chance = 1 / (3 if kind == 'act' else 2)
        require(all(len(v) == (3 if kind == 'act' else 2) and len(set(v.values())) == 1 for v in strata),
                'Selector-to-letter leakage')
        accuracy[kind] = chance
    return dict(status='PASS', version=2, rows=len(rows), cases=len(cases),
                rows_by_kind=dict(Counter(r['kind'] for r in rows)),
                cases_by_family=dict(Counter(v[0]['family'] for v in cases.values())),
                selector_only_best_accuracy=accuracy, selector_conditioning='within case; each digit and joint digits',
                human_reviews_completed=0, model_inference=False)


def write_new(path, text):
    with Path(path).open('x', encoding='utf8') as stream:
        stream.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true', help='Create V2, inventory and blank review CSV; refuses overwrite')
    p.add_argument('--data', type=Path, default=HERE / 'pilot_two_routes_v2.jsonl')
    p.add_argument('--review', type=Path, default=HERE / 'Human_Review.csv')
    a = p.parse_args()
    source = HERE / 'pilot_two_routes.jsonl'
    require(sha(source) == V1_SHA, 'Original pilot hash changed')
    if a.build:
        inventory_path = HERE / 'pilot_v2_inventory.json'
        require(not any(x.exists() for x in [a.data, a.review, inventory_path]), 'Build targets already exist')
        rows = repair(read_rows(source))
        result = validate_rows(rows)
        write_new(a.data, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        with a.review.open('x', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['id', 'case', 'kind', 'prompt', *ANNOTATIONS])
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in ['id', 'case', 'kind', 'prompt']})
        result.update(v1_sha256=sha(source), v2_sha256=sha(a.data), review_sha256=sha(a.review),
                      generator_sha256=sha(__file__), review_rows=len(rows))
        write_new(inventory_path, json.dumps(result, indent=2) + '\n')
    else:
        rows = read_rows(a.data)
        result = validate_rows(rows)
        require(rows == repair(read_rows(source)), 'V2 differs from deterministic repair')
        inventory = json.loads((HERE / 'pilot_v2_inventory.json').read_text())
        require(sha(a.data) == inventory['v2_sha256'], 'V2 digest changed')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
