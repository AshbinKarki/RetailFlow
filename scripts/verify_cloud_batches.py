"""Verify existing RetailFlow Bronze/Silver S3 objects without uploading."""
import argparse
import base64
import json
from pathlib import Path

import boto3

ROLES = {
    "bronze": ("retailflow-ingestion", "RetailFlowIngestionRole", "csv"),
    "silver": ("retailflow-transform", "RetailFlowTransformationRole", "parquet"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--layer", choices=ROLES, required=True)
    args = parser.parse_args()
    profile, role, extension = ROLES[args.layer]
    manifest = json.loads(Path(f"reports/{args.layer}_batch_manifest.json").read_text(encoding="utf-8"))
    batches = manifest["batches"]
    if args.layer == "silver" and manifest["status"] != "PASS":
        raise RuntimeError("Silver quality gate has not passed")
    if len(batches) != manifest["batch_count"] or sum(b["rows"] for b in batches) != manifest["source_rows"]:
        raise RuntimeError("Manifest reconciliation failed")
    if len({b["s3_key"] for b in batches}) != len(batches):
        raise RuntimeError("Duplicate manifest object keys")
    session = boto3.Session(profile_name=profile, region_name="us-east-2")
    identity = session.client("sts").get_caller_identity()
    if f":assumed-role/{role}/" not in identity["Arn"]:
        raise RuntimeError(f"Expected IAM role {role}")
    s3 = session.client("s3")
    prefix = f"{args.layer}/online_retail/source_sha256={manifest['source_sha256']}/"
    expected = {}
    for index, batch in enumerate(batches, 1):
        key = batch["s3_key"]
        if key != f"{prefix}invoice_date={batch['invoice_date']}/transactions.{extension}":
            raise RuntimeError(f"Unexpected object key: {key}")
        expected[key] = batch["size_bytes"]
        head = s3.head_object(Bucket=args.bucket, Key=key, ExpectedBucketOwner=identity["Account"], ChecksumMode="ENABLED")
        checksum = base64.b64encode(bytes.fromhex(batch["sha256"])).decode("ascii")
        metadata = head.get("Metadata", {})
        if (head["ContentLength"] != batch["size_bytes"]
                or head.get("ChecksumSHA256") != checksum
                or head.get("ServerSideEncryption") != "AES256"
                or metadata.get("sha256") != batch["sha256"]
                or metadata.get("source-sha256") != manifest["source_sha256"]
                or metadata.get("row-count") != str(batch["rows"])
                or metadata.get("invoice-date") != batch["invoice_date"]):
            raise RuntimeError(f"S3 integrity verification failed: {key}")
        if index % 50 == 0 or index == len(batches):
            print(f"Verified {args.layer} objects: {index}/{len(batches)}", flush=True)
    # The existing transformation role has inventory-list permissions.
    if args.layer == "silver":
        observed = {}
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=args.bucket, Prefix=prefix, ExpectedBucketOwner=identity["Account"]):
            observed.update({obj["Key"]: obj["Size"] for obj in page.get("Contents", [])})
        if observed != expected:
            raise RuntimeError("Silver S3 inventory reconciliation failed")
    report = {"status": "SUCCESS", "mode": "verify", "layer": args.layer,
              "source_sha256": manifest["source_sha256"], "verified_objects": len(batches),
              "verified_rows": manifest["source_rows"], "uploaded_batches": 0}
    Path(f"reports/{args.layer}_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
