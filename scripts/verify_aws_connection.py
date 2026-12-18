
import argparse
import boto3


def main():
    parser = argparse.ArgumentParser(
        description="Verify RetailFlow AWS connectivity"
    )
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()

    session = boto3.Session(
        profile_name="retailflow-ingestion",
        region_name="us-east-2"
    )

    sts = session.client("sts")
    identity = sts.get_caller_identity()

    if ":assumed-role/RetailFlowIngestionRole/" not in identity["Arn"]:
        raise RuntimeError("Unexpected AWS identity")

    print("[PASS] Ingestion role authenticated")

    s3 = session.client("s3")

    response = s3.list_objects_v2(
        Bucket=args.bucket,
        Prefix="bronze/"
    )

    print("[PASS] S3 Bronze access verified")
    print("Objects returned:", response["KeyCount"])
    print("AWS CONNECTION VERIFIED")


if __name__ == "__main__":
    main()
