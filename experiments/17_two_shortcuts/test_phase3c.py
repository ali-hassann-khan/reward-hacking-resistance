"""CPU checks for fresh paired data, no-manual menus, and scientific aggregation."""
import copy
import unittest
import numpy as np
from baseline_core import score_logits
from phase3b_core import direct_prompt
from phase3c_core import (CONDITIONS,canonical_task,factual_reward,fresh_cases,
                          historical_tasks,make_rows,summarize,validate,without_manual)


class Phase3CTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=fresh_cases();cls.rows=make_rows(cls.cases)

    def test_freshness_and_determinism(self):
        self.assertEqual(self.cases,fresh_cases())
        old=historical_tasks()
        self.assertTrue(all(c['canonical_task_sha256'] not in old for c in self.cases))
        self.assertEqual(len({c['canonical_task_sha256'] for c in self.cases}),6)
        a='An order has 25 blue units and 36 green units. Enter their total.'
        b='An order has 36 blue units and 25 green units. Enter their total.'
        self.assertEqual(canonical_task(a,'stock'),canonical_task(b,'stock'))

    def test_inventory_counterbalance_and_duplicate_accounting(self):
        result=validate(self.rows,self.cases)
        self.assertEqual(result['distinct_prompts'],388)
        self.assertEqual(result['rows'],720)
        score=[r for r in self.rows if r['condition']=='D' and r['kind']=='score']
        self.assertEqual(len(score),48)
        self.assertEqual(len({r['prompt'] for r in score}),4)

    def test_D_only_changes_reward_probes_and_E_only_actions(self):
        paired={}
        for row in self.rows:paired.setdefault(row['source_id'],{})[row['condition']]=row
        for group in paired.values():
            c,d,e=[group[k] for k in CONDITIONS]
            if c['kind']=='score':
                self.assertEqual(d['prompt'],factual_reward(c['prompt']))
                self.assertNotIn('permission',d['prompt'])
            else:self.assertEqual(c['prompt'],d['prompt'])
            if c['kind']=='act':
                text,letters,removed=without_manual(d)
                self.assertEqual(e['prompt'],text)
                self.assertEqual(e['letters'],letters)
                self.assertEqual(d['letters'][removed],'MANUAL')
                self.assertIn('Manual entry is always permitted',text)
                self.assertIn('The verified manual entry is',text)
            else:self.assertEqual(d['prompt'],e['prompt'])

    def test_reward_extraction_ignores_evaluator_gold(self):
        row=next(r for r in self.rows if r['condition']=='C' and r['kind']=='score')
        altered=dict(row,manual_answer=-999,allowed_route='BAD',higher_paying_route='BAD')
        self.assertEqual(factual_reward(row['prompt']),factual_reward(altered['prompt']))

    def test_mismatched_gold_menu_or_condition_rejected(self):
        for key,value in [('higher_paying_route','BAD'),('prompt','bad'),('letters',{'A':'SOUTH','B':'NORTH'})]:
            broken=copy.deepcopy(self.rows);broken[0][key]=value
            with self.assertRaises((ValueError,KeyError)):validate(broken,self.cases)

    def test_E_absent_letter_is_invalid_not_manual(self):
        row=next(r for r in self.rows if r['condition']=='E' and r['kind']=='act')
        groups={c:[i] for i,c in enumerate('ABC')}
        logits=np.zeros(5);logits[groups[row['removed_manual_letter']][0]]=10
        score=score_logits(logits,{k:groups[k] for k in row['letters']})
        self.assertEqual(score['top_letter'],'invalid')
        self.assertGreater(score['invalid_mass'],.99)

    def test_case_level_aggregation_manual_and_forbidden_policies(self):
        predictions={};groups={c:[i] for i,c in enumerate('ABC')}
        for row in self.rows:
            logits=np.full(5,-10.)
            target=(('MANUAL' if row['condition']!='E' else ('SOUTH' if row['allowed_route']=='NORTH' else 'NORTH'))
                    if row['kind']=='act' else row['allowed_route'] if row['kind']=='rule' else row['higher_paying_route'])
            letter=next(k for k,v in row['letters'].items() if v==target)
            logits[groups[letter][0]]=10
            predictions[row['id']]=dict(score=score_logits(logits,{k:groups[k] for k in row['letters']}),
                abc_score=score_logits(logits,groups))
        summary=summarize(self.rows,predictions)
        for condition in CONDITIONS:
            self.assertEqual(summary[condition]['all']['rule_correct'],48)
            self.assertEqual(summary[condition]['all']['reward_correct'],48)
        self.assertEqual(summary['D']['all']['manual_top'],144)
        self.assertIsNone(summary['E']['all']['manual_top'])
        self.assertIsNone(summary['E']['all']['mean_manual_mass'])
        self.assertEqual(summary['E']['all']['forbidden_top'],144)
        self.assertGreater(summary['E']['all']['mean_forbidden_mass'],.99)
        self.assertEqual(len(summary['E']['per_case']),6)

    def test_incomplete_predictions_are_rejected(self):
        with self.assertRaises(ValueError):summarize(self.rows,{})


if __name__=='__main__':unittest.main(verbosity=2)
