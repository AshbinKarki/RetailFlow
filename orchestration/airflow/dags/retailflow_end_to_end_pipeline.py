"""Coordinate the independently validated RetailFlow historical replay DAGs."""
import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import Param, dag, get_current_context, task
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator

ROOT = Path('/opt/retailflow/workspace')
DATA_DAG = 'retailflow_data_pipeline'
ML_DAG = 'retailflow_ml_pipeline'
LOG = logging.getLogger(__name__)


from retailflow_quality_gates import (
    require,
    matching_report,
    check_data,
    check_ml,
)


@dag(
    dag_id='retailflow_end_to_end_pipeline',
    description='Historical replay: verified DE success gates frozen-model inference',
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(minutes=90),
    default_args={'retries': 0, 'execution_timeout': timedelta(minutes=5)},
    params={
        'lake_bucket': Param('', type='string', description='Existing RetailFlow lake bucket name'),
        'mode': Param('verify', type='string', enum=['verify', 'publish'],
                      description='verify is read-only for Bronze/Silver; publish can create missing objects'),
    },
    tags=['retailflow', 'end-to-end', 'historical-replay'],
)
def retailflow_end_to_end_pipeline():
    @task
    def prepare_run():
        context = get_current_context()
        bucket = context['params']['lake_bucket']
        mode = context['params']['mode']
        require(isinstance(bucket, str) and 3 <= len(bucket) <= 63 and
                re.fullmatch(r'retailflow-lake-[a-z0-9-]+', bucket), 'Invalid lake bucket name')
        require(mode in {'verify', 'publish'}, 'Invalid replay mode')
        require(ROOT.is_dir(), 'Worker runtime workspace is not mounted')
        parent = context['run_id']
        # Stable, bounded IDs; a retry or manual clear cannot silently reset a child.
        token = hashlib.sha256(parent.encode('utf-8')).hexdigest()
        return {'parent_run_id': parent, 'bucket': bucket, 'mode': mode,
                'data_run_id': f'e2e__{token}__data', 'ml_run_id': f'e2e__{token}__ml'}

    config = prepare_run()
    trigger_data = TriggerDagRunOperator(
        task_id='trigger_data_pipeline',
        trigger_dag_id=DATA_DAG,
        trigger_run_id="{{ ti.xcom_pull(task_ids='prepare_run')['data_run_id'] }}",
        conf={'lake_bucket': "{{ ti.xcom_pull(task_ids='prepare_run')['bucket'] }}",
              'mode': "{{ ti.xcom_pull(task_ids='prepare_run')['mode'] }}"},
        wait_for_completion=True, deferrable=True, poke_interval=10,
        allowed_states=['success'], failed_states=['failed'],
        reset_dag_run=False, retries=0, execution_timeout=timedelta(minutes=60),
    )

    @task
    def validate_data_gate(config):
        path, report = matching_report(ROOT / 'runs', 'run-*/reports/pipeline_summary.json',
                                       config['data_run_id'])
        check_data(report, config['mode'])
        LOG.info('Data gate passed for %s: %s', config['data_run_id'], path)
        return str(path)

    data_report = validate_data_gate(config)
    trigger_ml = TriggerDagRunOperator(
        task_id='trigger_ml_pipeline',
        trigger_dag_id=ML_DAG,
        trigger_run_id="{{ ti.xcom_pull(task_ids='prepare_run')['ml_run_id'] }}",
        conf={}, wait_for_completion=True, deferrable=True, poke_interval=10,
        allowed_states=['success'], failed_states=['failed'],
        reset_dag_run=False, retries=0, execution_timeout=timedelta(minutes=15),
    )

    @task
    def end_to_end_summary(config, data_report):
        path, data = matching_report(ROOT / 'runs', 'run-*/reports/pipeline_summary.json',
                                     config['data_run_id'])
        require(str(path) == data_report, 'Data report path changed')
        check_data(data, config['mode'])
        ml_path, ml = matching_report(ROOT / 'ml_runs', 'ml-run-*/reports/ml_pipeline_summary.json',
                                      config['ml_run_id'])
        check_ml(ml)
        summary = {
            'status': 'SUCCESS', 'run_id': config['parent_run_id'],
            'mode': config['mode'], 'data_run_id': config['data_run_id'],
            'ml_run_id': config['ml_run_id'], 'data_report_path': str(path),
            'ml_report_path': str(ml_path), 'rows': data['rows'],
            'bronze_batches': data['bronze_batches'], 'silver_batches': data['silver_batches'],
            'bronze_uploaded': data['bronze_uploaded'], 'silver_uploaded': data['silver_uploaded'],
            'gold_tests_passed': data['gold_tests_passed'], 'gold_rebuilt': data['gold_rebuilt'],
            'snapshot_date': ml['snapshot_date'], 'customers_scored': ml['customers_scored'],
            'predicted_purchasers': ml['predicted_purchasers'],
            'top_ranked_customers': ml['top_ranked_customers'],
            'reference_feature_values_matched': ml['reference_feature_values_matched'],
            'model_name': ml['model_name'], 'model_version': ml['model_version'],
            'model_sha256': ml['model_sha256'], 'config_sha256': ml['config_sha256'],
            'target_labels_used': ml['target_labels_used'], 'model_retrained': ml['model_retrained'],
            'finished_at': datetime.now(timezone.utc).isoformat(),
        }
        root = ROOT / 'end_to_end_runs'
        root.mkdir(exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix='e2e-', dir=root))
        target = workspace / 'end_to_end_summary.json'
        tmp = workspace / '.summary.tmp'
        tmp.write_text(json.dumps(summary, indent=2,
                       allow_nan=False), encoding='utf-8')
        os.replace(tmp, target)
        LOG.info('End-to-end summary: %s', json.dumps(summary, indent=2))
        LOG.info('Report saved: %s', target)
        return summary

    final = end_to_end_summary(config, data_report)
    config >> trigger_data >> data_report >> trigger_ml >> final


retailflow_end_to_end_pipeline()
