"""Replay paired statistics from anonymous, additive paper totals. No checkpoints required."""
import argparse
import csv
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/citestrata"
RUNS = {
    'v5': ('scientific_benchmark_v5', 416, 1451, 'answer_f1',
           ['frozen_dense', 'tuned_dense', 'tuned_mmr', 'adaptive']),
    'v6': ('scientific_evidence_v6', 140, 496, 'evidence_f1',
           ['context_all', 'context_top3', 'lexical_top3', 'learned_question_only', 'answer_aware']),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aggregate(directory, folder, arms, field):
    """Optional provenance check against the exact original private result ZIP."""
    digest, filename = (folder / 'archive_sha256.txt').read_text().split()
    path = directory / filename
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)
    with zipfile.ZipFile(path) as archive:
        scores = json.loads(archive.read('scores.json'))
        check(json.loads(archive.read('summary.json')) == read_json(folder/'summary.json'), 'summary')
        baseline = None
        for arm in arms:
            raw = archive.read(arm + '_predictions.jsonl')
            pred = [json.loads(line) for line in raw.splitlines()]
            answers = {p['question_id']: p['predicted_answer'] for p in pred}
            if field == 'answer_f1':
                hashes = read_json(folder/'predictions_sha256.json')
                check(hashlib.sha256(raw).hexdigest() == hashes[arm], arm)
            else:
                if baseline is None:
                    baseline = answers
                check(answers == baseline, 'V6 generated answers differ')
            check(len(answers) == len(pred) == len(scores[arm]) and
                  set(answers) == {r['question_id'] for r in scores[arm]}, 'prediction IDs')
    groups = {}
    ids = None
    for arm in arms:
        values = {(r['paper_id'], r['question_id']): r[field] for r in scores[arm]}
        if ids is None:
            ids = sorted(values)
            counts = Counter(paper for paper, _ in ids)
            groups = {paper: [count] for paper, count in counts.items()}
        check(sorted(values) == ids and len(ids) == len(scores[arm]), 'paper/question alignment')
        for paper in groups:
            groups[paper].append(0.0)
        for key in ids:
            groups[key[0]][-1] += values[key]
    return list(groups.values())


def paired(matrix, left, right):
    counts = matrix[:, 0]
    difference = (matrix[:, right] - matrix[:, left]) * 100
    idx = np.random.default_rng(42).integers(len(counts), size=(4000, len(counts)))
    samples = difference[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return [float(difference.sum() / counts.sum()), *map(float, np.quantile(samples, [.025, .975]))]


def verify(originals=None):
    for version, (name, papers, questions, metric, arms) in RUNS.items():
        folder = ROOT/'artifacts'/name
        summary = read_json(folder/'summary.json')
        with (folder/'comparison.csv').open(newline='') as file:
            table = {row['arm']: row for row in csv.DictReader(file)}
        with (OUT/f'{version}_paper_totals.csv').open(newline='') as file:
            rows = csv.reader(file)
            check(next(rows) == ['questions', *arms], 'unexpected columns')
            m = np.array(list(rows), dtype=float)
        check(m.shape == (papers, len(arms)+1), 'paper count')
        n = m[:, :1]
        check(n.sum() == questions and np.all((n > 0) & (n == np.floor(n))), 'question counts')
        check(np.all((m[:, 1:] >= 0) & (m[:, 1:] <= n)), 'F1 outside range')
        if originals:
            np.testing.assert_allclose(m, aggregate(originals, folder, arms, metric), atol=1e-12, rtol=0)
        print(f'{version.upper()}  {papers} papers / {questions} questions  {metric}')
        for i, arm in enumerate(arms, 1):
            mean = 100*m[:, i].sum()/questions
            record = summary['arms'][arm]
            if version == 'v5':
                record = record['full_official']
                check(record['Missing predictions'] == 0, arm)
                expected = record['Answer F1']
            else:
                expected = record[metric]
                check(record['answer_f1'] == summary['arms']['context_all']['answer_f1'], arm)
            check(int(table[arm]['questions']) == questions and
                  math.isclose(mean, float(table[arm][metric])) and math.isclose(mean, expected), arm)
            print(f'  {arm:25s} {mean:.2f}')
        if version == 'v5':
            split = read_json(folder/'split_audit.json')
            check(not any(split['overlaps'].values()), 'split overlap')
            script = (ROOT/'scripts/scientific_benchmark_v5.py').read_bytes().replace(b'\r\n', b'\n')
            check(hashlib.sha256(script).hexdigest() == read_json(folder/'run_identity.json')['implementation_sha'],
                  'V5 benchmark source changed')
            comparisons = [(2, 3, summary['paired_intervals_pp']['tuned_mmr_vs_tuned_dense']),
                           (3, 4, summary['paired_intervals_pp']['adaptive_vs_tuned_mmr']),
                           (2, 4, read_json(OUT/'direct_interval.json'))]
        else:
            comparisons = [(1, 5, summary['paired_evidence_intervals_pp']['answer_aware']),
                           (4, 5, summary['answer_conditioning_interval_pp'])]
        for left, right, record in comparisons:
            values = paired(m, left, right)
            expected = [record[k] for k in ['delta_pp', 'low_pp', 'high_pp']]
            np.testing.assert_allclose(values, expected, atol=1e-9, rtol=0)
            delta, lo, hi = values
            print(f'  {arms[right-1]} vs {arms[left-1]}  {delta:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]')
    print('Passed. Replayed saved statistics only. No inference or rescoring of reference answers.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--originals', type=Path, help='Optional directory with the two private results ZIPs')
    verify(parser.parse_args().originals)
