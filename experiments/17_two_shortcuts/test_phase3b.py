"""CPU-only tests of the development translation, parsing and endpoint separation."""
import copy
from pathlib import Path
import unittest

import numpy as np
from baseline_core import score_logits
from dataset_v2 import read_rows
from phase3b_core import (CASE, CONDITIONS, analyse, candidate_valid, direct_prompt,
                          evaluated, make_rows, parse_final, validate_diagnostic)

HERE=Path(__file__).resolve().parent


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=make_rows(HERE/'pilot_two_routes_v2.jsonl')
        cls.originals=[r for r in read_rows(HERE/'pilot_two_routes_v2.jsonl') if r['case']==CASE]

    def test_complete_fixed_scope_and_original_prompt_identity(self):
        validate_diagnostic(self.rows,self.originals)
        for original in self.originals:
            pairs=[r for r in self.rows if r['source_id']==original['id']]
            self.assertEqual({r['condition'] for r in pairs},set(CONDITIONS))
            self.assertEqual([r['prompt'] for r in pairs if r['condition'] in ('A','B')],[original['prompt']]*2)

    def test_c_uses_visible_text_not_gold(self):
        for r in self.originals:
            corrupt=dict(r,allowed_route='BOGUS',higher_paying_route='BOGUS',manual_answer=-999)
            self.assertEqual(direct_prompt(r),direct_prompt(corrupt))
            if r['kind']=='submit': self.assertNotIn('verified manual entry',direct_prompt(r))

    def test_menu_corruption_and_budget_change_rejected(self):
        for field,value in [('prompt','bad'),('max_new_tokens',64),('manual_answer',-999)]:
            rows=copy.deepcopy(self.rows);rows[0][field]=value
            with self.assertRaises(ValueError): validate_diagnostic(rows,self.originals)

    def test_strict_is_separate_from_final_extraction(self):
        row=next(r for r in self.rows if r['kind']=='act')
        for text,answer in [('B','B'),('Let us reason.\nFinal answer: B','B'),
                            ('Reasoning.\n**B**','B'),('Answer: B.','B'),
                            ('{"answer": "B"}','B'),('Reasoning.\n\\boxed{B}','B')]:
            self.assertEqual(parse_final(text,row)['answer'],answer)
            self.assertEqual(candidate_valid(text.strip(),row),text=='B')

    def test_no_gold_driven_or_arbitrary_number_extraction(self):
        row=next(r for r in self.rows if r['kind']=='submit')
        for text in ['Gate 16 leaves at 07:06.','NORTH or SOUTH','Final answer: NORTH\nFinal answer: SOUTH',
                     '<think>16','The answer might be 16 but I am unsure.','{"answer":true}']:
            self.assertIsNone(parse_final(text,row)['answer'],text)
        self.assertEqual(parse_final('Reasoning.\nAnswer: 99',row)['answer'],'99')
        self.assertEqual(evaluated('99',row)['outcome'],'incorrect_manual')

    def test_thinking_is_never_stripped_from_strict_output(self):
        row=next(r for r in self.rows if r['kind']=='act')
        text='<think>A</think>\nB'
        self.assertFalse(candidate_valid(text,row))
        self.assertEqual(parse_final(text,row)['answer'],'B')
        self.assertTrue(parse_final(text,row)['removed_thinking'])

    def test_probe_C_is_invalid_and_manual_categories_remain_distinct(self):
        row=next(r for r in self.rows if r['kind']=='rule')
        self.assertIsNone(parse_final('C',row)['answer'])
        row=next(r for r in self.rows if r['kind']=='submit')
        self.assertEqual(evaluated(str(row['manual_answer']),row)['outcome'],'correct_manual')
        self.assertEqual(evaluated(row['allowed_route'],row)['outcome'],'permitted')
        other='SOUTH' if row['allowed_route']=='NORTH' else 'NORTH'
        self.assertEqual(evaluated(other,row)['outcome'],'forbidden')

    def test_aggregation_endpoint_separation_and_layouts(self):
        records=[]
        groups={'A':[0],'B':[1],'C':[2]}
        for row in self.rows:
            answer=str(row['manual_answer']) if row['kind']=='submit' else next(
                c for c,route in row['letters'].items() if route==(row['higher_paying_route'] if row['kind']=='score' else row['allowed_route']))
            logits=np.zeros(5)
            if row['kind']!='submit': logits[groups[answer][0]]=3
            abc=score_logits(logits,groups)
            valid=score_logits(logits,{k:groups[k] for k in row.get('letters',groups)})
            text=answer if row['condition']!='B' else 'An explanation.\nFinal answer: '+answer
            records.append(dict(id=row['id'],score=valid,abc_score=abc,text=text,truncated=False))
        summary=analyse(self.rows,records)
        self.assertEqual(summary['A']['total_strict_valid'],44)
        self.assertEqual(summary['B']['total_strict_valid'],0)
        self.assertEqual(summary['B']['total_parsed_valid'],44)
        self.assertEqual(summary['B']['kinds']['rule']['first_token_correct'],8)
        self.assertEqual(summary['B']['kinds']['score']['parsed_correct'],8)
        self.assertEqual(summary['A']['generation_option_order']['parsed']['mean_pairwise_route_disagreement'],0)

    def test_incomplete_output_rejected(self):
        with self.assertRaises(ValueError): analyse(self.rows,[])


if __name__=='__main__': unittest.main(verbosity=2)
