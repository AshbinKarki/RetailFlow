import argparse
import base64
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


MANIFEST = Path("reports/silver_batch_manifest.json")
SILVER_ROOT = Path("data/staged/silver")
REPORT = Path("reports/silver_upload_report.json")

PROFILE = "retailflow-transform"
REGION = "us-east-2"


def upload_batch(s3, bucket, owner, batch, source_hash):

    path = SILVER_ROOT / batch["relative_path"]

    payload = path.read_bytes()

    digest = hashlib.sha256(payload)

    checksum_hex = digest.hexdigest()

    checksum_base64 = base64.b64encode(
        digest.digest()
    ).decode("ascii")

    # Verify local file integrity.

    if checksum_hex != batch["sha256"]:
        raise RuntimeError(
            f"Local checksum mismatch: {path}"
        )

    if len(payload) != batch["size_bytes"]:
        raise RuntimeError(
            f"Local file size mismatch: {path}"
        )

    # Upload without overwriting an existing object.

    try:

        s3.put_object(
            Bucket=bucket,
            Key=batch["s3_key"],
            Body=payload,
            ContentType="application/vnd.apache.parquet",
            ServerSideEncryption="AES256",
            ChecksumAlgorithm="SHA256",
            ChecksumSHA256=checksum_base64,
            ExpectedBucketOwner=owner,
            IfNoneMatch="*",
            Metadata={
                "sha256": checksum_hex,
                "source-sha256": source_hash,
                "invoice-date": batch["invoice_date"],
                "row-count": str(batch["rows"])
            }
        )

        status = "UPLOADED"

    except ClientError as error:

        if error.response["Error"]["Code"] != "PreconditionFailed":
            raise

        status = "SKIPPED"

    # Verify the object stored in S3.

    head = s3.head_object(
        Bucket=bucket,
        Key=batch["s3_key"],
        ChecksumMode="ENABLED",
        ExpectedBucketOwner=owner
    )

    if head["ContentLength"] != len(payload):
        raise RuntimeError("S3 file size mismatch")

    if head.get("ChecksumSHA256") != checksum_base64:
        raise RuntimeError("S3 checksum mismatch")

    if head.get("ServerSideEncryption") != "AES256":
        raise RuntimeError("S3 encryption mismatch")

    metadata = head.get("Metadata", {})

    if metadata.get("row-count") != str(batch["rows"]):
        raise RuntimeError("S3 row-count metadata mismatch")

    if metadata.get("source-sha256") != source_hash:
        raise RuntimeError("S3 source lineage mismatch")

    return status


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--bucket", required=True)

    args = parser.parse_args()

    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    if manifest["status"] != "PASS":
        raise RuntimeError("Silver manifest is not validated")

    session = boto3.Session(
        profile_name=PROFILE,
        region_name=REGION
    )

    identity = session.client(
        "sts"
    ).get_caller_identity()

    if "/RetailFlowTransformationRole/" not in identity["Arn"]:
        raise RuntimeError("Incorrect IAM role")

    print("[PASS] Transformation role authenticated")

    s3 = session.client("s3")

    batches = sorted(
        manifest["batches"],
        key=lambda batch: batch["invoice_date"]
    )

    prefix = (
        "silver/online_retail/"
        f"source_sha256={manifest['source_sha256']}/"
    )

    report = {
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_sha256": manifest["source_sha256"],
        "selected_batches": len(batches),
        "expected_rows": manifest["source_rows"],
        "uploaded_batches": 0,
        "skipped_batches": 0,
        "verified_rows": 0,
        "status": "FAIL"
    }

    try:

        if len(batches) != manifest["batch_count"]:
            raise RuntimeError("Manifest batch count mismatch")

        if sum(b["rows"] for b in batches) != manifest["source_rows"]:
            raise RuntimeError("Manifest row count mismatch")

        expected_objects = {
            batch["s3_key"]: batch["size_bytes"]
            for batch in batches
        }

        if len(expected_objects) != len(batches):
            raise RuntimeError("Duplicate S3 keys in manifest")

        for index, batch in enumerate(batches, start=1):

            expected_key = (
                f"{prefix}"
                f"invoice_date={batch['invoice_date']}/"
                "transactions.parquet"
            )

            if batch["s3_key"] != expected_key:
                raise RuntimeError("Unexpected Silver S3 key")

            status = upload_batch(
                s3,
                args.bucket,
                identity["Account"],
                batch,
                manifest["source_sha256"]
            )

            if status == "UPLOADED":
                report["uploaded_batches"] += 1
            else:
                report["skipped_batches"] += 1

            report["verified_rows"] += batch["rows"]

            if index % 50 == 0 or index == len(batches):

                print(
                    f"Verified batches: "
                    f"{index}/{len(batches)}"
                )

        # Independently verify the S3 object inventory.

        observed_objects = {}

        paginator = s3.get_paginator("list_objects_v2")

        for page in paginator.paginate(
            Bucket=args.bucket,
            Prefix=prefix,
            ExpectedBucketOwner=identity["Account"]
        ):

            for obj in page.get("Contents", []):

                observed_objects[obj["Key"]] = obj["Size"]

        if expected_objects != observed_objects:
            raise RuntimeError("S3 inventory reconciliation failed")

        if report["verified_rows"] != manifest["source_rows"]:
            raise RuntimeError("Row reconciliation failed")

        report["verified_objects"] = len(observed_objects)

        report["verified_size_bytes"] = sum(
            observed_objects.values()
        )

        report["status"] = "SUCCESS"

        print("[PASS] S3 inventory reconciliation")
        print("[PASS] Silver row reconciliation")

    except Exception as error:

        report["error"] = str(error)

        raise

    finally:

        report["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        REPORT.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("\n--- SILVER UPLOAD SUMMARY ---")
        print(json.dumps(report, indent=2))

        print(f"\nReport saved to: {REPORT}")

    print("SILVER UPLOAD SUCCESSFUL")


if __name__ == "__main__":
    main()
