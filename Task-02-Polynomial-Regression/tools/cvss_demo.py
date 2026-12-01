"""CVSS 3.1 base score: exact formula vs. my degree-4 polynomial model.

Usage:  python cvss_demo.py [path/to/coefficients_degree4.csv]
Needs only the Python standard library and the coefficient file
(outputs/B_cvss_scores/tables/coefficients_degree4.csv).

Input vector order and codes (my ordinal coding):
 AV: PHYSICAL 0, LOCAL 1, ADJACENT 2, NETWORK 3      AC: HIGH 0, LOW 1
 PR: HIGH 0, LOW 1, NONE 2                           UI: REQUIRED 0, NONE 1
 S : UNCHANGED 0, CHANGED 1                          C, I, A: NONE 0, LOW 1, HIGH 2
"""
import csv, math, sys, os

FEATS = ['attackVector', 'attackComplexity', 'privilegesRequired', 'userInteraction',
         'scope', 'confidentialityImpact', 'integrityImpact', 'availabilityImpact']

def load_terms(path):
    return [(r['term'], float(r['coefficient'])) for r in csv.DictReader(open(path))]

def predict(terms, x):
    """Evaluate the fitted polynomial (coefficients are on the raw ordinal codes)."""
    d = dict(zip(FEATS, x)); total = 0.0
    for term, coef in terms:
        if term == '1':                      # intercept
            total += coef; continue
        v = 1.0
        for f in term.split(' '):            # 'a b' = product, 'a^2' = power
            if '^' in f:
                name, p = f.split('^'); v *= d[name] ** int(p)
            else:
                v *= d[f]
        total += coef * v
    return total

def roundup(x):
    i = int(round(x * 100000))
    return i / 100000.0 if i % 10000 == 0 else (math.floor(i / 10000) + 1) / 10.0

def exact_score(x):
    """Official CVSS 3.1 base-score formula."""
    AV, AC, PR, UI, S, C, I, A = x
    av = {3: .85, 2: .62, 1: .55, 0: .20}[AV]
    ac = {1: .77, 0: .44}[AC]
    pr = {2: .85, 1: (.68 if S else .62), 0: (.50 if S else .27)}[PR]
    ui = {1: .85, 0: .62}[UI]
    w = {2: .56, 1: .22, 0: 0.0}
    iss = 1 - (1 - w[C]) * (1 - w[I]) * (1 - w[A])
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if S else 6.42 * iss
    expl = 8.22 * av * ac * pr * ui
    if impact <= 0:
        return 0.0
    return roundup(min(1.08 * (impact + expl), 10)) if S else roundup(min(impact + expl, 10))

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        'outputs', 'B_cvss_scores', 'tables', 'coefficients_degree4.csv')
    terms = load_terms(path)
    print(f'{len(terms)} coefficients loaded from {path}\n')
    examples = {
        'N/L/N/N/U/H/H/H (9.8)':            (3, 1, 2, 1, 0, 2, 2, 2),
        'N/L/N/N/C/H/H/H (10.0)':           (3, 1, 2, 1, 1, 2, 2, 2),
        'N/L/N/N/U/N/N/H (7.5)':            (3, 1, 2, 1, 0, 0, 0, 2),
        'N/L/N/R/C/L/L/L':                  (3, 1, 2, 0, 1, 1, 1, 1),
        'L/L/L/R/U/H/H/H':                  (1, 1, 1, 0, 0, 2, 2, 2),
        'P/H/H/R/U/N/N/L (rare combination)': (0, 0, 0, 0, 0, 0, 0, 1),
        'N/L/N/N/U/N/N/N (C=I=A=None)':     (3, 1, 2, 1, 0, 0, 0, 0),
    }
    print(f'{"vector":38s} {"exact":>6s} {"model":>8s} {"error":>8s}')
    for name, v in examples.items():
        e, m = exact_score(v), predict(terms, v)
        print(f'{name:38s} {e:6.1f} {m:8.3f} {m - e:+8.3f}')
