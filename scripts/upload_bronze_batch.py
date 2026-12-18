
import argparse
import base64
import hashlib
import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def upload_batch(s3, bucket, owner, input_dir, manifest, batch):
    file_path = input_dir / batch["relative_path"]
    payload = file_path.read_bytes()

    digest = hashlib.sha256(payload)

    if digest.hexdigest() != batch["sha256"]:
        raise ValueError("Local file checksum mismatch")

    if len(payload) != batch["size_bytes"]:
        raise ValueError("Local file size mismatch")

    print("[PASS] Local file integrity verified")

    checksum = base64.b64encode(
        digest.digest()
    ).decode("utf-8")

    key = batch["s3_key"]

    if not key.startswith("bronze/"):
        raise ValueError("Invalid Bronze destination")

    try:
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload,
            ContentType="text/csv",
            ServerSideEncryption="AES256",
            ChecksumAlgorithm="SHA256",
            ChecksumSHA256=checksum,
            ExpectedBucketOwner=owner,
            IfNoneMatch="*",
            Metadata={
                "sha256": digest.hexdigest(),
                "source-sha256": manifest["source_sha256"],
                "invoice-date": batch["invoice_date"],
                "row-count": str(batch["rows"])
            }
        )

        status = "UPLOADED"

    except ClientError as error:
        code = error.response["Error"]["Code"]

        if code in ("PreconditionFailed", "412"):
            status = "SKIPPED"
        else:
            raise

    # Verify the object stored in AWS
    response = s3.head_object(
        Bucket=bucket,
        Key=key,
        ExpectedBucketOwner=owner,
        ChecksumMode="ENABLED"
    )

    if response["ContentLength"] != len(payload):
        raise RuntimeError("S3 file size mismatch")

    if response.get("ChecksumSHA256") != checksum:
        raise RuntimeError("S3 checksum mismatch")

    print("[PASS] S3 file integrity verified")
    print("Status:", status)
    print("Batch date:", batch["invoice_date"])
    print("Rows:", batch["rows"])
    print("S3 location:", f"s3://{bucket}/{key}")

    return status


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bucket", required=True)
    parser.add_argument("--date", required=True)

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

    matches = [
        batch for batch in manifest["batches"]
        if batch["invoice_date"] == args.date
    ]

    if len(matches) != 1:
        raise ValueError("Batch date not found or ambiguous")

    session = boto3.Session(
        profile_name="retailflow-ingestion",
        region_name="us-east-2"
    )

    identity = session.client("sts").get_caller_identity()

    if ":assumed-role/RetailFlowIngestionRole/" not in identity["Arn"]:
        raise RuntimeError("Unexpected AWS identity")

    s3 = session.client("s3")

    upload_batch(
        s3,
        args.bucket,
        identity["Account"],
        args.input_dir,
        manifest,
        matches[0]
    )

    print("BRONZE BATCH VERIFIED")


if __name__ == "__main__":
    main()
