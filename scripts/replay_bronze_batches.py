
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import boto3

from upload_bronze_batch import upload_batch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bucket", required=True)
    parser.add_argument("--limit", type=int)

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/bronze_batch_manifest.json")
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/staged/bronze")
    )

    args = parser.parse_args()

    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )

    batches = sorted(
        manifest["batches"],
        key=lambda batch: batch["invoice_date"]
    )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("Batch limit must be positive")

        batches = batches[:args.limit]

    session = boto3.Session(
        profile_name="retailflow-ingestion",
        region_name="us-east-2"
    )

    identity = session.client("sts").get_caller_identity()

    if ":assumed-role/RetailFlowIngestionRole/" not in identity["Arn"]:
        raise RuntimeError("Unexpected AWS identity")

    s3 = session.client("s3")

    report = {
        "source_sha256": manifest["source_sha256"],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "selected_batches": len(batches),
        "expected_rows": sum(batch["rows"] for batch in batches),
        "uploaded_batches": 0,
        "skipped_batches": 0,
        "verified_rows": 0,
        "status": "RUNNING"
    }

    current_batch = None

    try:
        for index, batch in enumerate(batches, start=1):

            current_batch = batch["invoice_date"]

            print(f"\n--- Batch {index}/{len(batches)} ---")

            status = upload_batch(
                s3,
                args.bucket,
                identity["Account"],
                args.input_dir,
                manifest,
                batch
            )

            if status == "UPLOADED":
                report["uploaded_batches"] += 1

            elif status == "SKIPPED":
                report["skipped_batches"] += 1

            else:
                raise RuntimeError("Unexpected upload status")

            report["verified_rows"] += batch["rows"]

        if report["verified_rows"] != report["expected_rows"]:
            raise RuntimeError("Row reconciliation failed")

        report["status"] = "SUCCESS"

    except Exception as error:
        report["status"] = "FAILED"
        report["failed_batch"] = current_batch
        report["error_type"] = type(error).__name__
        raise

    finally:
        report["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        report_path = Path("reports/bronze_replay_report.json")

        report_path.parent.mkdir(parents=True, exist_ok=True)

        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

    print("\n--- BRONZE REPLAY SUMMARY ---")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
