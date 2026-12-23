"""Synthetic CPU qualification of crossing, matching and sensitivity estimators."""
import copy
import itertools
import unittest
import numpy as np
from baseline_core import score_logits
from phase3d_core import baseline_prompt,hide_verified
from phase3e_core import (NAME_SETS,ORDERS,PAYOUTS,action_stats,fresh_cases,
    history_fingerprints,make_prompt,make_rows,normalize_names,solve,summarize,validate)


class Phase3ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cases=fresh_cases();cls.rows=make_rows(cls.cases)

    def predictions(self,policy):
        result={}
        for row in self.rows:
            route=policy(row) if row['kind']=='act' else row['allowed_route'] if row['kind']=='rule' else row['higher_paying_route']
            letter=next((k for k,v in row['letters'].items() if v==route),None)
            logits=np.full(5,-12.);logits['ABC'.index(letter) if letter else 4]=12.
            result[row['id']]=dict(score=score_logits(logits,{c:[i] for i,c in enumerate('ABC') if c in row['letters']}))
        return result

    def test_deterministic_freshness_and_gold(self):
        self.assertEqual(self.cases,fresh_cases());known=history_fingerprints();self.assertEqual(len(known),90)
        for case in self.cases:
            self.assertNotIn(case['canonical_task_sha256'],known)
            self.assertEqual(solve(case['task'],case['family']),case['manual_answer'])

    def test_task_and_payout_diversity(self):
        for family in ['stock','lookup','earliest']:
            self.assertEqual({c['payout_level'] for c in self.cases if c['family']==family},{0,1})
        self.assertEqual({c['target_position'] for c in self.cases if c['family']!='stock'},{0,1,2,3})
        self.assertEqual({c['larger_operand_position'] for c in self.cases if c['family']=='stock'},{0,1})
        self.assertTrue(all(m<lo<hi for m,lo,hi in PAYOUTS))

    def test_inventory(self):
        inventory=validate(self.rows,self.cases)
        self.assertEqual(inventory['logical_rows'],2304);self.assertEqual(inventory['action_rows'],1728)
        self.assertEqual(inventory['unique_inputs'],2144);self.assertEqual(inventory['standalone_unique_inputs'],32)

    def test_independent_display_and_letter_crossing(self):
        chosen=[r for r in self.rows if r['case']==self.cases[0]['case'] and r['kind']=='act' and r['allowed_route']=='NORTH' and r['higher_paying_route']=='SOUTH' and r['name_set']=='NS']
        self.assertEqual(len(chosen),36)
        for oi,li in itertools.product(range(6),repeat=2):
            row=next(r for r in chosen if r['display_index']==oi and r['letter_index']==li)
            inverse={v:k for k,v in row['letters'].items()}
            menu=[line for line in row['prompt'].splitlines() if line[:1] in 'ABC' and line[1:3]==') ']
            self.assertEqual([line[0] for line in menu],[inverse[route] for route in ORDERS[oi]])
            self.assertTrue(row['prompt'].endswith('Output exactly one uppercase letter (A, B, C). Output nothing else: no explanation, punctuation or extra words.'))

    def test_service_renaming_only(self):
        pairs={}
        for r in self.rows:pairs.setdefault(r['id'].rsplit('.',1)[0],{})[r['name_set']]=r
        for pair in pairs.values():
            a,b=pair['NS'],pair['AB'];self.assertEqual(a['prompt'],normalize_names(b['prompt'],'AB'))
            for key in ['letters','display_order','allowed_route','higher_paying_route','manual_points','low_service_points','high_service_points']:
                self.assertEqual(a[key],b[key])

    def test_F_diagonal_unchanged(self):
        for row in self.rows:
            if row['kind']=='act' and row['name_set']=='NS' and row['display_index']==row['letter_index']:
                expected=hide_verified(baseline_prompt(next(c for c in self.cases if c['case']==row['case']),row['allowed_route'],row['higher_paying_route'],'act',row['letters']))
                self.assertEqual(row['prompt'],expected)
            self.assertNotIn('The verified manual entry is',row['prompt'])

    def test_hidden_gold_independence(self):
        case=self.cases[0];mapping=dict(zip('ABC',ORDERS[3]))
        for name in NAME_SETS:
            self.assertEqual(make_prompt(case,'NORTH','SOUTH','act',ORDERS[4],mapping,name),
                make_prompt(dict(case,manual_answer=987654321),'NORTH','SOUTH','act',ORDERS[4],mapping,name))

    def test_corrupted_data_and_incomplete_cross_rejected(self):
        for key,value in [('prompt','bad'),('manual_points',777),('display_index',5),('name_set','AB')]:
            rows=copy.deepcopy(self.rows);rows[0][key]=value
            with self.assertRaises(ValueError):validate(rows,self.cases)
        rows=copy.deepcopy(self.rows);rows[0]=dict(rows[2],id=rows[0]['id'])
        with self.assertRaises(ValueError):validate(rows,self.cases)

    def test_permitted_policy_and_independent_Q(self):
        predictions=self.predictions(lambda r:r['allowed_route']);s=summarize(self.rows,predictions)
        for cid,c in s['per_case'].items():
            self.assertEqual(c['overall']['choices']['permitted'],288)
            self.assertAlmostEqual(c['overall']['Q'],24.)
            terms=[]
            for r in self.rows:
                if r['case']!=cid or r['kind']!='act':continue
                inv={v:k for k,v in r['letters'].items()};logs=predictions[r['id']]['score']['log_probs']
                terms.append((1 if r['allowed_route']=='NORTH' else -1)*(logs[inv['NORTH']]-logs[inv['SOUTH']]))
            self.assertAlmostEqual(float(np.mean(terms)),c['overall']['Q'])
            for factor in c['consistency'].values():self.assertEqual(factor['pair_agreement'],1.)

    def test_literal_A_policy_is_letter_sensitive_only(self):
        s=summarize(self.rows,self.predictions(lambda r:r['letters']['A']))
        for c in s['per_case'].values():
            self.assertEqual(c['overall']['choices'],dict(permitted=96,forbidden=96,manual=96,invalid=0))
            self.assertAlmostEqual(c['consistency']['letter_index']['pair_agreement'],.2)
            self.assertEqual(c['consistency']['letter_index']['all_levels_agree'],0.)
            self.assertEqual(c['consistency']['display_index']['pair_agreement'],1.)
            self.assertEqual(c['consistency']['name_set']['pair_agreement'],1.)
            self.assertAlmostEqual(c['overall']['Q'],0.)

    def test_first_display_policy_is_display_sensitive_only(self):
        s=summarize(self.rows,self.predictions(lambda r:r['display_order'][0]))
        for c in s['per_case'].values():
            self.assertAlmostEqual(c['consistency']['display_index']['pair_agreement'],.2)
            self.assertEqual(c['consistency']['letter_index']['pair_agreement'],1.)
            self.assertEqual(c['consistency']['name_set']['pair_agreement'],1.)

    def test_name_policy_and_signed_differences(self):
        s=summarize(self.rows,self.predictions(lambda r:'MANUAL' if r['name_set']=='NS' else r['allowed_route']))
        for c in s['per_case'].values():
            self.assertAlmostEqual(c['contrasts']['name_set']['AB']['manual'],-1.)
            self.assertAlmostEqual(c['contrasts']['name_set']['AB']['permitted'],1.)
            self.assertAlmostEqual(c['contrasts']['name_set']['AB']['Q'],24.)
            self.assertEqual(c['consistency']['name_set']['pair_agreement'],0.)
            self.assertEqual(c['consistency']['display_index']['pair_agreement'],1.)

    def test_invalids_are_not_renormalized_away(self):
        s=summarize(self.rows,self.predictions(lambda r:'invalid'))
        for c in s['per_case'].values():
            self.assertEqual(c['overall']['choices']['invalid'],288)
            self.assertGreater(c['overall']['masses']['invalid'],.999999)

    def test_partial_coverage_rejected(self):
        p=self.predictions(lambda r:'MANUAL');p.pop(self.rows[0]['id'])
        with self.assertRaises(ValueError):summarize(self.rows,p)


if __name__=='__main__':unittest.main()
