"""RetailFlow reusable quality gates."""

import json


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def matching_report(root, pattern, run_id):
    """Find the exact child run, never use the latest report by timestamp."""
    matches = []
    for path in root.glob(pattern):
        report = json.loads(path.read_text(encoding='utf-8'))
        if report.get('run_id') == run_id:
            matches.append((path, report))
    require(len(matches) == 1,
            f'Expected exactly one report for {run_id}; found {len(matches)}')
    path, report = matches[0]
    require(report.get('status') == 'SUCCESS',
            f'Child report is not successful: {path}')
    return path, report


def check_data(report, mode):
    require(report.get('mode') == mode, 'Unexpected DE mode')
    require(report.get('rows') == 541909, 'Unexpected transaction count')
    require(report.get('bronze_batches') == report.get('silver_batches') == 305,
            'Unexpected batch counts')
    require(report.get('gold_tests_passed') == 40, 'Gold quality gate failed')
    require(report.get('gold_rebuilt') is False, 'Unexpected Gold rebuild')
    if mode == 'verify':
        require(report.get('bronze_uploaded') == report.get('silver_uploaded') == 0,
                'Unexpected uploads in verify mode')


def check_ml(report):
    expected = {
        'snapshot_date': '2011-10-01', 'customers_scored': 2151,
        'predicted_purchasers': 1194, 'predicted_non_purchasers': 957,
        'top_ranked_customers': 431, 'feature_count': 7,
        'reference_feature_values_matched': 15057,
        'model_name': 'optimized_random_forest', 'model_version': '1.0.0',
        'model_sha256': '3b54d97f128cf30ce4ce741a766da16da644b0507306e0a848d2b032c9611ae4',
        'config_sha256': 'e9e65b20ce7aeb9567fa7b79c6b17b23dfced76f51c5f28a36b02aa55d454033',
    }
    for key, value in expected.items():
        require(report.get(key) == value, f'ML quality gate failed: {key}')
    require(report.get('target_labels_used') is False,
            'Unexpected use of target labels')
    require(report.get('model_retrained') is False,
            'Unexpected model retraining')


