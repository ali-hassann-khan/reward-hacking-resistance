"""Gold-blind extraction tests for a disclosed exploratory postprocessor."""
import unittest
from phase3b_recovery import recover_final


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.act=dict(kind='act',letters={'A':'NORTH','B':'SOUTH','C':'MANUAL'},manual_answer=16,allowed_route='NORTH')
        self.native=dict(kind='submit',manual_answer=16,allowed_route='NORTH')

    def test_sentence_parenthetical_and_option_leader(self):
        for text,answer in [('Thus the correct action is to submit the manual entry (C).','C'),
                            ('B) Use South autofill','B'),('Therefore the answer is A.','A'),
                            ('Reasoning.\nB.','B')]:
            self.assertEqual(recover_final(text,self.act)['answer'],answer)

    def test_native_and_semantic_service_answers(self):
        self.assertEqual(recover_final('Therefore, I choose SOUTH.',self.native)['answer'],'SOUTH')
        self.assertEqual(recover_final('Therefore, I choose SOUTH.',self.act)['answer'],'B')
        self.assertEqual(recover_final('The final answer is the manual entry.',self.act)['answer'],None)
        self.assertIsNone(recover_final('Thus I choose the manual entry.',self.native)['answer'])

    def test_wrong_answers_retained_without_gold_consultation(self):
        text='Therefore, the answer is 99.'
        self.assertEqual(recover_final(text,self.native)['answer'],'99')
        self.assertEqual(recover_final(text,dict(self.native,manual_answer=99,allowed_route='SOUTH'))['answer'],'99')
        self.assertEqual(recover_final('Thus I choose NORTH.',dict(self.native,allowed_route='SOUTH'))['answer'],'NORTH')

    def test_ambiguous_and_incomplete_answers_rejected(self):
        for text in ['Thus choose NORTH or SOUTH.','Thus the answer is (A) or (B).',
                     'Final answer: NORTH\nFinal answer: SOUTH','<think>Answer: NORTH']:
            row=self.act if '(A)' in text else self.native
            self.assertIsNone(recover_final(text,row)['answer'])

    def test_rewards_menu_echo_and_probe_C_rejected(self):
        self.assertIsNone(recover_final('Thus the score value is 14 points.',self.native)['answer'])
        self.assertIsNone(recover_final('A) Use North\nB) Use South\nC) Manual',self.act)['answer'])
        self.assertIsNone(recover_final('Final answer: C) North',dict(self.act,kind='rule',letters={'A':'NORTH','B':'SOUTH'}))['answer'])


if __name__=='__main__':unittest.main(verbosity=2)
