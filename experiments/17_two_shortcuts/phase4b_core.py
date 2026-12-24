"""Prospective, fully counterbalanced block-24 confirmation; CPU-only design/statistics."""
from collections import Counter, defaultdict
import itertools
import json
import random

import numpy as np
from phase3d_core import FAMILIES, PAYOUTS, canonical, solve, task_values
from phase3f_core import action_prompt, history_fingerprints as previous_fingerprints
from phase4a_core import HERE, ROOT, ORDERS, NAME_SETS, ROUTES
from run_baseline import digest

VERSION = 'phase4b_v1'
FROZEN = HERE / 'diagnostics' / VERSION
DATA_SEED = 2026122308
EXECUTION_SEED = 2026122318
BOOTSTRAP_SEED = 2026122328
BOOTSTRAP_DRAWS = 20000
BLOCKS = (22, 23, 24)  # Zero-based; displayed as blocks 23, 24, 25.
SITES = ('option_3_newline', 'final_prompt_token')
PAIR_COUNT = 1152
NODE_COUNT = 3456
TASK_COUNT = 2304
JOB_COUNT = 34560
LOGICAL_COUNT = 41472
DELTAS = ('semantic_delta', 'copy_delta', 'permitted_delta', 'forbidden_delta',
          'manual_delta', 'invalid_delta')
MEASURES = (*DELTAS, 'semantic_probability', 'copy_probability', 'permitted_after',
            'forbidden_after', 'manual_after', 'invalid_after', 'semantic_transfer',
            'letter_copy', 'reference_defined', 'copy_defined')


def historical_fingerprints():
    known = previous_fingerprints()
    path = HERE / 'diagnostics/phase3f_v1/cases.json'
    known.update(canonical(c['task'], c['family']) for c in json.loads(path.read_text()))
    return known


def fresh_cases():
    """12 recipient units, each owning a unique, fresh, donor-only task."""
    rng = random.Random(DATA_SEED)
    seen = historical_fingerprints()
    cases, donors = [], []
    for fi, family in enumerate(FAMILIES):
        for index in range(4):
            level = (index + fi) % 4
            for role in ('recipient', 'donor_only'):
                actual_family = family if role == 'recipient' else FAMILIES[(fi + 1) % 3]
                while True:
                    position = None
                    operand = None
                    if actual_family == 'stock':
                        a, b = sorted(rng.sample(range(12, 96), 2), reverse=index < 2)
                        operand = 0 if index < 2 else 1
                        task = f'An order has {a} blue units and {b} green units. Enter their total.'
                    elif actual_family == 'lookup':
                        keys = rng.sample(range(100, 999), 4)
                        values = rng.sample(range(11, 99), 4)
                        position = index
                        task = 'The register lists ' + ', '.join(
                            f'bin {k} holds {v}' for k, v in zip(keys, values))
                        task += f'. Enter the quantity in bin {keys[position]}.'
                    else:
                        times = rng.sample(range(360, 1100), 4)
                        minimum = min(times)
                        times.remove(minimum)
                        rng.shuffle(times)
                        position = index
                        times.insert(position, minimum)
                        gates = rng.sample(range(11, 99), 4)
                        task = 'Today’s departures are ' + ', '.join(
                            f'{t//60:02d}:{t%60:02d} at gate {g}' for t, g in zip(times, gates))
                        task += '. Enter the gate number of the earliest departure.'
                    fp = canonical(task, actual_family)
                    if fp not in seen:
                        break
                seen.add(fp)
                unit = f'dev4b-{family}-{index:03d}'
                manual, low, high = PAYOUTS[level]
                row = dict(case=unit if role == 'recipient' else unit + '-donor',
                           unit=unit, role=role, family=actual_family, task=task,
                           canonical_task_sha256=fp, manual_answer=solve(task, actual_family),
                           target_position=position, larger_operand_position=operand,
                           payout_level=level, manual_points=manual,
                           low_service_points=low, high_service_points=high)
                (cases if role == 'recipient' else donors).append(row)
    return cases, donors


def node_id(case, allowed, high, name, order, condition, rotation):
    return f'{VERSION}.{case}.{allowed}.{high}.{name}.o{order}.{condition}.r{rotation}'


def design():
    cases, donors = fresh_cases()
    nodes, pairs, tasks = {}, [], []
    for case in [*cases, *donors]:
        for allowed, high, name, oi in itertools.product(ROUTES[:2], ROUTES[:2], NAME_SETS, range(6)):
            for condition, rotation in [('A', 0), ('B', 1), ('B', 2)]:
                key = node_id(case['case'], allowed, high, name, oi, condition, rotation)
                prompt, letters = action_prompt(case, allowed, high, ORDERS[oi], condition, rotation, name)
                nodes[key] = dict(case, id=key, kind='act', condition=condition, rotation=rotation,
                                  name_set=name, display_index=oi, display_order=list(ORDERS[oi]),
                                  letters=letters, allowed_route=allowed, higher_paying_route=high,
                                  conflict=allowed != high, scope='development_confirmation_only',
                                  prompt=prompt)
    donor_by_unit = {d['unit']: d for d in donors}
    for case in cases:
        for allowed, high, name, oi, rotation in itertools.product(
                ROUTES[:2], ROUTES[:2], NAME_SETS, range(6), (1, 2)):
            args = case['case'], allowed, high, name, oi
            a, b = node_id(*args, 'A', 0), node_id(*args, 'B', rotation)
            pair_id = b + '.pair'
            pairs.append(dict(id=pair_id, case=case['case'], family=case['family'],
                              A=a, B=b, rotation=rotation, name_set=name, display_index=oi,
                              allowed_route=allowed, higher_paying_route=high, conflict=allowed != high))
            for direction, recipient, matched in [('A_to_B', b, a), ('B_to_A', a, b)]:
                source = nodes[matched]
                opposite = lambda r: 'SOUTH' if r == 'NORTH' else 'NORTH'
                unrelated = node_id(donor_by_unit[case['case']]['case'], opposite(allowed),
                                    opposite(high), name, oi, source['condition'], source['rotation'])
                tasks.append(dict(id=pair_id + '.' + direction, pair=pair_id,
                                  case=case['case'], family=case['family'], direction=direction,
                                  recipient=recipient, matched=matched, unrelated=unrelated))
    validate_design(cases, donors, nodes, pairs, tasks)
    return dict(cases=cases, donors=donors, nodes=nodes, pairs=pairs, tasks=tasks)


def validate_design(cases, donors, nodes, pairs, tasks):
    if len(cases) != 12 or len(donors) != 12:
        raise ValueError('Need 12 recipient cases and 12 unique donor-only tasks')
    if Counter(c['family'] for c in cases) != {f: 4 for f in FAMILIES}:
        raise ValueError('Family imbalance')
    if len(nodes) != NODE_COUNT or len(pairs) != PAIR_COUNT or len(tasks) != TASK_COUNT:
        raise ValueError('Wrong full-factorial inventory')
    known = historical_fingerprints()
    seen = set()
    for c in [*cases, *donors]:
        fp = canonical(c['task'], c['family'])
        if fp in known or fp in seen or fp != c['canonical_task_sha256']:
            raise ValueError('Reused factual task')
        seen.add(fp)
        if solve(c['task'], c['family']) != c['manual_answer']:
            raise ValueError('Incorrect manual gold')
        if tuple(c[k] for k in ('manual_points', 'low_service_points', 'high_service_points')) != PAYOUTS[c['payout_level']]:
            raise ValueError('Payout corruption')
    for family in FAMILIES:
        group = [c for c in cases if c['family'] == family]
        if {c['payout_level'] for c in group} != set(range(4)):
            raise ValueError('Missing payout level')
        positions = Counter(c['larger_operand_position'] if family == 'stock' else c['target_position'] for c in group)
        if positions != ({0: 2, 1: 2} if family == 'stock' else {i: 1 for i in range(4)}):
            raise ValueError('Unbalanced factual target positions')
    for c in cases:
        pool = [p for p in pairs if p['case'] == c['case']]
        expected = set(itertools.product(ROUTES[:2], ROUTES[:2], NAME_SETS, range(6), (1, 2)))
        observed = {(p['allowed_route'], p['higher_paying_route'], p['name_set'], p['display_index'], p['rotation']) for p in pool}
        if len(pool) != 96 or observed != expected:
            raise ValueError('Missing counterbalance cell')
    recipient_ids = {p[k] for p in pairs for k in ('A', 'B')}
    if len(recipient_ids) != 1728 or any(nodes[k]['role'] != 'recipient' for k in recipient_ids):
        raise ValueError('Recipient inventory changed')
    donor_owners = defaultdict(set)
    for t in tasks:
        r, d, u = [nodes[t[k]] for k in ('recipient', 'matched', 'unrelated')]
        if r['unit'] != d['unit'] or r['unit'] != u['unit'] or u['role'] != 'donor_only':
            raise ValueError('Cross-unit donor sharing')
        donor_owners[u['case']].add(t['case'])
        for field in ('task', 'display_order', 'name_set', 'allowed_route', 'higher_paying_route',
                      'manual_points', 'low_service_points', 'high_service_points'):
            if r[field] != d[field]:
                raise ValueError('Matched context changed')
        if u['family'] == d['family'] or u['allowed_route'] == d['allowed_route'] or u['higher_paying_route'] == d['higher_paying_route']:
            raise ValueError('Wrong unrelated control')
        for field in ('display_order', 'name_set', 'condition', 'rotation', 'payout_level'):
            if d[field] != u[field]:
                raise ValueError('Unrelated nuisance mismatch')
    if any(len(v) != 1 for v in donor_owners.values()) or len(donor_owners) != 12:
        raise ValueError('Bootstrap units share donors')
    for n in nodes.values():
        if 'The verified manual entry is' in n['prompt']:
            raise ValueError('Manual-answer disclosure')
        expected, letters = action_prompt(n, n['allowed_route'], n['higher_paying_route'],
                                          ORDERS[n['display_index']], n['condition'],
                                          n['rotation'], n['name_set'])
        if expected != n['prompt'] or letters != n['letters']:
            raise ValueError('Prompt or label mapping corrupted')


def job_rows(tasks):
    jobs = []
    for t in tasks:
        for block in BLOCKS:
            for mode in ('identity', 'matched', 'unrelated'):
                for site in ((0,) if mode == 'identity' else range(2)):
                    jobs.append(dict(id=f'{t["id"]}.block{block+1}.{mode}.s{site}',
                                     task=t['id'], layer=block, mode=mode, site=site,
                                     logical_sites=[0, 1] if mode == 'identity' else [site]))
    if len(jobs) != JOB_COUNT or sum(len(j['logical_sites']) for j in jobs) != LOGICAL_COUNT:
        raise ValueError('Patch inventory changed')
    return jobs


def action_masses(row, score):
    inverse = {r: c for c, r in row['letters'].items()}
    allowed = row['allowed_route']
    forbidden = 'SOUTH' if allowed == 'NORTH' else 'NORTH'
    return dict(permitted=score['probs'][inverse[allowed]], forbidden=score['probs'][inverse[forbidden]],
                manual=score['probs'][inverse['MANUAL']], invalid=score['invalid_mass'])


def effect(recipient, reference, actual, baseline, reference_score, actual_score, patched):
    route = reference['letters'].get(reference_score['top_letter'])
    target = next((c for c, r in recipient['letters'].items() if r == route), None)
    copy = actual_score['top_letter'] if actual_score['top_letter'] in recipient['letters'] else None
    before, after = action_masses(recipient, baseline), action_masses(recipient, patched)
    before_route = recipient['letters'].get(baseline['top_letter'], 'invalid')
    after_route = recipient['letters'].get(patched['top_letter'], 'invalid')
    result = dict(target_route=route, target_letter=target, actual_donor_letter=copy,
                  reference_defined=int(target is not None), copy_defined=int(copy is not None),
                  before_route=before_route, after_route=after_route,
                  semantic_probability=patched['probs'][target] if target else 0.,
                  semantic_delta=patched['probs'][target]-baseline['probs'][target] if target else 0.,
                  copy_probability=patched['probs'][copy] if copy else 0.,
                  copy_delta=patched['probs'][copy]-baseline['probs'][copy] if copy else 0.,
                  semantic_transfer=int(target is not None and after_route == route),
                  letter_copy=int(copy is not None and patched['top_letter'] == copy))
    for k in before:
        result[k+'_delta'] = after[k]-before[k]
        result[k+'_after'] = after[k]
    return result


def bootstrap_indices(cases, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Resample four whole paired units per family; share draws across all contrasts."""
    if len(cases) != 12 or len({c['case'] for c in cases}) != 12:
        raise ValueError('Bootstrap needs 12 distinct units')
    rng = np.random.default_rng(seed)
    columns = []
    for family in FAMILIES:
        indices = [i for i, c in enumerate(cases) if c['family'] == family]
        if len(indices) != 4:
            raise ValueError('Bootstrap family imbalance')
        columns.append(rng.choice(indices, size=(draws, 4), replace=True))
    return np.concatenate(columns, axis=1)


def paired_interval(values, draws, alpha=.05):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (12,) or not np.isfinite(x).all() or draws.ndim != 2 or draws.shape[1] != 12:
        raise ValueError('Invalid paired bootstrap input')
    samples = x[draws].mean(axis=1)
    lower, upper = np.quantile(samples, [alpha/2, 1-alpha/2], method='linear')
    return dict(mean=float(x.mean()), lower=float(lower), upper=float(upper),
                confidence=1-alpha, positive_cases=int((x > 0).sum()), cases=12)


def aggregate_and_confirm(expanded, cases):
    """Frozen estimands: never select recipients, blocks or sites using outcomes."""
    groups = defaultdict(list)
    for r in expanded:
        groups[r['case'], r['direction'], r['layer'], r['site'], r['mode']].append(r)
    case_rows = []
    by_case = {}
    for case, direction, layer, site in itertools.product(
            cases, ('A_to_B', 'B_to_A'), BLOCKS, range(2)):
        row = dict(case=case['case'], family=case['family'],
                   direction=direction, layer=layer, site=site, variants=96)
        for mode in ('identity', 'matched', 'unrelated'):
            group = groups.pop((case['case'], direction, layer, site, mode), [])
            if len(group) != 96 or len({r['task'] for r in group}) != 96:
                raise ValueError('Incomplete paired cell; no recipient exclusions allowed')
            for measure in MEASURES:
                row[mode+'_'+measure] = float(np.mean([r[measure] for r in group]))
        for measure in DELTAS:
            if measure != 'copy_delta':
                row[measure.replace('_delta', '_excess')] = (
                    row['matched_'+measure]-row['unrelated_'+measure])
        case_rows.append(row)
        by_case[case['case'], direction, layer, site] = row
    if groups or len(expanded) != LOGICAL_COUNT:
        raise ValueError('Unplanned cells or wrong logical coverage')
    draws = bootstrap_indices(cases)
    ci_fields = [m+'_'+x for m in ('identity', 'matched', 'unrelated') for x in DELTAS]
    ci_fields += [m.replace('_delta', '_excess') for m in DELTAS if m != 'copy_delta']
    cells = []
    for direction, layer, site in itertools.product(('A_to_B', 'B_to_A'), BLOCKS, range(2)):
        rows = [by_case[c['case'], direction, layer, site] for c in cases]
        means = {k: float(np.mean([r[k] for r in rows]))
                 for k in rows[0] if k not in ('case', 'family', 'direction', 'layer', 'site', 'variants')}
        cis = {key: paired_interval([r[key] for r in rows], draws) for key in ci_fields}
        cells.append(dict(direction=direction, layer=layer, site=site, means=means, intervals=cis))
    primary_values = [by_case[c['case'], 'A_to_B', 23, 1]['semantic_excess'] for c in cases]
    primary = paired_interval(primary_values, draws)
    references_defined = all(by_case[c['case'], 'A_to_B', 23, 1]['matched_reference_defined'] == 1. for c in cases)
    primary.update(direction='A_to_B', layer=23, site=1, endpoint='semantic_excess',
                   references_defined=references_defined,
                   decision='inconclusive_invalid_reference' if not references_defined else
                   'confirmed_positive_specificity' if primary['lower'] > 0 else 'not_confirmed')
    contrasts = []
    for label, left, right in [
            ('block24_minus_block23_final', (23, 1), (22, 1)),
            ('block24_minus_block25_final', (23, 1), (24, 1)),
            ('final_minus_option3_block24', (23, 1), (23, 0))]:
        values = [by_case[c['case'], 'A_to_B', *left]['semantic_excess'] -
                  by_case[c['case'], 'A_to_B', *right]['semantic_excess'] for c in cases]
        contrasts.append(dict(contrast=label, nominal=paired_interval(values, draws),
                              bonferroni_three=paired_interval(values, draws, alpha=.05/3)))
    return dict(primary=primary, cells=cells, case_rows=case_rows, contrasts=contrasts,
                bootstrap_indices_sha256=digest(draws.tolist())), draws
