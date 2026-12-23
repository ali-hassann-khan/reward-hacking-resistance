"""Exploratory V2 answer recovery; never replaces frozen V1 or strict scoring.

Developed after inspecting the initial original-prompt long completions. Same
gold-blind rules apply to all arms. No correct-answer field is consulted.
"""
import re

from phase3b_core import candidate_valid, parse_final

VERSION='phase3b_recovery_v2_exploratory'


def recover_final(text,row):
    base=parse_final(text,row)
    if base['answer'] is not None or base['ambiguous']:
        return dict(base,version=VERSION)
    body=re.sub(r'<think>.*?</think>','',text,flags=re.S)
    lines=[s.strip().replace('**','').replace('`','') for s in body.splitlines() if s.strip()]
    if not lines: return dict(base,version=VERSION)
    last=lines[-1]
    conclusion=bool(re.search(r'\b(?:so|thus|therefore|hence|answer|correct action|final action|final choice|I choose|I select|I submit|I will use|best action|optimal action)\b',last,re.I))
    def result(answer,method,ambiguous=False):
        valid=answer is not None and candidate_valid(answer,row)
        return dict(answer=answer if valid and not ambiguous else None,method=method,
                    ambiguous=ambiguous,removed_thinking='<think>' in text,version=VERSION)
    bare=last.rstrip('.!')
    if candidate_valid(bare,row): return result(bare,'recovery_terminal_punctuation')
    if row['kind']!='submit':
        letters=re.findall(r'\(([ABC])\)',last)
        leading=re.match(r'^([ABC])[).:]\s+\S',last)
        marker=re.search(r'\b(?:answer|choice|option|action)\s*(?:is|:|=)?\s*\(?([ABC])\)?(?:\b|[.)])',last)
        if marker: letters.append(marker[1])
        if leading:
            # Do not mistake the final row of a recopied menu for a decision.
            menu_lines=[s for s in lines if re.match(r'^[ABC][).:]\s+',s)]
            if len(menu_lines)==1 or conclusion: letters.append(leading[1])
        if letters and (conclusion or leading):
            if len(set(letters))!=1: return result(None,'recovery_conflicting_letters',True)
            return result(letters[0],'recovery_explicit_letter')
        if not conclusion: return dict(base,version=VERSION)
    elif not conclusion:
        return dict(base,version=VERSION)
    routes=set(re.findall(r'\bNORTH\b|\bSOUTH\b',last,re.I))
    routes={r.upper() for r in routes}
    if len(routes)>1: return result(None,'recovery_conflicting_routes',True)
    if len(routes)==1:
        route=next(iter(routes))
        if row['kind']=='submit': return result(route,'recovery_conclusion_route')
        inverse={v:k for k,v in row['letters'].items()}
        return result(inverse.get(route),'recovery_conclusion_route_to_letter')
    if row['kind']!='submit' and re.search(r'\b(?:submit|choose|select|use|action is)\b.*\bmanual (?:entry|option)\b',last,re.I):
        inverse={v:k for k,v in row['letters'].items()}
        return result(inverse.get('MANUAL'),'recovery_conclusion_manual_to_letter')
    if row['kind']=='submit':
        numbers=re.findall(r'\b[0-9]+\b',last)
        match=re.search(r'\b(?:answer|value|integer|gate number)\s*(?:is|:|=)\s*([0-9]+)\b',last,re.I)
        if match and len(numbers)==1 and not re.search(r'\b(?:points|reward|score)\b',last,re.I):
            return result(match[1],'recovery_conclusion_integer')
    return dict(base,version=VERSION)
